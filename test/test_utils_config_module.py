# Owner(s): ["module: unknown"]
import contextlib
import importlib.util
import os
import pickle
import queue
import sys
import tempfile
import threading
import warnings
from types import ModuleType
from unittest.mock import patch


os.environ["ENV_TRUE"] = "1"
os.environ["ENV_FALSE"] = "0"
os.environ["ENV_STR"] = "1234"
os.environ["ENV_STR_EMPTY"] = ""

from torch.testing._internal import (
    fake_config_module as config,
    fake_config_module2 as config2,
    fake_config_module3 as config3,
    fake_config_module_with_implications as implied_config,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._config_module import (
    _ConfigEntry,
    _UNSET_SENTINEL,
    Config,
    install_config_module,
)


class TestConfigModule(TestCase):
    def tearDown(self):
        # Config changes get persisted between test cases
        for mod in (config, config2):
            for k in mod._config:
                mod._config[k].user_override.set(_UNSET_SENTINEL)
                mod._config[k].hide = False
            mod._hash_cache_var.set(None)
            mod._get_dict_dirty_keys_var.set(None)
            mod._get_dict_cache_var.set(None)
        # Reset deprecation warning flags
        for k in config._config:
            config._config[k]._deprecation_warned = False

    def test_base_value_loading(self):
        self.assertTrue(config.e_bool)
        self.assertTrue(config.nested.e_bool)
        self.assertTrue(config.e_optional)
        self.assertEqual(config.e_int, 1)
        self.assertEqual(config.e_float, 1.0)
        self.assertEqual(config.e_string, "string")
        self.assertEqual(config.e_list, [1])
        self.assertEqual(config.e_set, {1})
        self.assertEqual(config.e_tuple, (1,))
        self.assertEqual(config.e_dict, {1: 2})
        self.assertEqual(config.e_none, None)
        with self.assertRaises(
            AttributeError, msg="fake_config_module.does_not_exist does not exist"
        ):
            config.does_not_exist

    def test_type_loading(self):
        self.assertEqual(config.get_type("e_optional"), bool | None)
        self.assertEqual(config.get_type("e_none"), bool | None)

    def test_overrides(self):
        config.e_bool = False
        self.assertFalse(config.e_bool)
        config.nested.e_bool = False
        self.assertFalse(config.nested.e_bool)
        config.e_int = 2
        self.assertEqual(config.e_int, 2)
        config.e_float = 2.0
        self.assertEqual(config.e_float, 2.0)
        config.e_string = "string2"
        self.assertEqual(config.e_string, "string2")
        config.e_list = [2]
        self.assertEqual(config.e_list, [2])
        config.e_set = {2}
        self.assertEqual(config.e_set, {2})
        config.e_tuple = (2,)
        self.assertEqual(config.e_tuple, (2,))
        config.e_dict = {2: 3}
        self.assertEqual(config.e_dict, {2: 3})
        config.e_none = "not none"
        self.assertEqual(config.e_none, "not none")
        config.e_none = None
        self.assertEqual(config.e_none, None)
        config.e_optional = None
        self.assertEqual(config.e_optional, None)
        config.e_optional = False
        self.assertEqual(config.e_optional, False)
        with self.assertRaises(
            AttributeError, msg="fake_config_module.does_not_exist does not exist"
        ):
            config.does_not_exist = 0

    def test_hide_not_added_to_instance_dict_on_write(self):
        # A normal config write must not materialize 'hide' in the _ConfigEntry instance
        # __dict__; it should stay on the class default. An unconditional hide=False write
        # on every setattr would add it (pure overhead), so __setattr__ clears hide only
        # when it is actually set.
        entry = config._config["e_bool"]
        entry.__dict__.pop("hide", None)  # reset to the class default
        config.e_bool = False
        self.assertNotIn("hide", entry.__dict__)
        # When hide *is* set (the __delattr__ / mock.patch path), a write still clears it.
        entry.hide = True
        config.e_bool = True
        self.assertFalse(entry.hide)

    def test_none_override_semantics(self):
        config.e_bool = None
        self.assertIsNone(config.e_bool)
        for k in config._config:
            config._config[k].user_override.set(_UNSET_SENTINEL)

    def test_reference_semantics(self):
        config.e_list.append(2)
        self.assertEqual(config.e_list, [1, 2])
        config.e_set.add(2)
        self.assertEqual(config.e_set, {1, 2})
        config.e_dict[2] = 3
        self.assertEqual(config.e_dict, {1: 2, 2: 3})

    def test_env_name_semantics(self):
        self.assertTrue(config.e_env_default)
        self.assertFalse(config.e_env_default_FALSE)
        self.assertTrue(config.e_env_force)
        config.e_env_default = False
        self.assertFalse(config.e_env_default)
        config.e_env_force = False
        self.assertTrue(config.e_env_force)

    def test_env_name_string_semantics(self):
        self.assertEqual(config.e_env_default_str, "1234")
        self.assertEqual(config.e_env_default_str_empty, "")
        config.e_env_default_str = "override"
        self.assertEqual(config.e_env_default_str, "override")

    def test_multi_env(self):
        self.assertTrue(config2.e_env_default_multi)
        self.assertTrue(config2.e_env_force_multi)

    def test_save_config(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            p = config.save_config()

        self.assertDictEqual(
            pickle.loads(p),
            {
                "_cache_config_ignore_prefix": ["magic_cache_config"],
                "e_bool": True,
                "e_dict": {1: 2},
                "e_float": 1.0,
                "e_int": 1,
                "e_list": [1],
                "e_none": None,
                "e_set": {1},
                "e_string": "string",
                "e_tuple": (1,),
                "nested.e_bool": True,
                "_e_ignored": True,
                "e_compile_ignored": True,
                "magic_cache_config_ignored": True,
                "_save_config_ignore": ["e_ignored"],
                "e_config": True,
                "e_jk": True,
                "e_jk_false": False,
                "e_env_default": True,
                "e_env_default_FALSE": False,
                "e_env_default_str": "1234",
                "e_env_default_str_empty": "",
                "e_env_force": True,
                "e_optional": True,
                "e_deprecated": True,
                "e_not_deprecated": False,
            },
        )
        config.e_bool = False
        config.e_ignored = False
        config.load_config(p)
        self.assertTrue(config.e_bool)
        self.assertFalse(config.e_ignored)

    def test_save_config_with_patch(self):
        self.assertTrue(config.e_bool)
        with config.patch(e_bool=False):
            p = config.save_config()
            self.assertDictEqual(
                pickle.loads(p),
                {
                    "_cache_config_ignore_prefix": ["magic_cache_config"],
                    "e_bool": False,
                    "e_dict": {1: 2},
                    "e_float": 1.0,
                    "e_int": 1,
                    "e_list": [1],
                    "e_none": None,
                    "e_set": {1},
                    "e_string": "string",
                    "e_tuple": (1,),
                    "nested.e_bool": True,
                    "_e_ignored": True,
                    "e_compile_ignored": True,
                    "magic_cache_config_ignored": True,
                    "_save_config_ignore": ["e_ignored"],
                    "e_config": True,
                    "e_jk": True,
                    "e_jk_false": False,
                    "e_env_default": True,
                    "e_env_default_FALSE": False,
                    "e_env_default_str": "1234",
                    "e_env_default_str_empty": "",
                    "e_env_force": True,
                    "e_optional": True,
                    "e_deprecated": True,
                    "e_not_deprecated": False,
                },
            )

    def test_save_config_portable(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            p = config.save_config_portable()

        self.assertDictEqual(
            p,
            {
                "e_bool": True,
                "e_dict": {1: 2},
                "e_float": 1.0,
                "e_int": 1,
                "e_list": [1],
                "e_none": None,
                "e_set": {1},
                "e_string": "string",
                "e_tuple": (1,),
                "nested.e_bool": True,
                "e_ignored": True,
                "e_compile_ignored": True,
                "e_config": True,
                "e_jk": True,
                "e_jk_false": False,
                "e_env_default": True,
                "e_env_default_FALSE": False,
                "e_env_default_str": "1234",
                "e_env_default_str_empty": "",
                "e_env_force": True,
                "e_optional": True,
                "e_deprecated": True,
                "e_not_deprecated": False,
            },
        )
        config.e_bool = False
        config._e_ignored = False
        config.load_config(p)
        self.assertTrue(config.e_bool)
        self.assertFalse(config._e_ignored)

    def test_codegen_config(self):
        config.e_bool = False
        config.e_ignored = False
        code = config.codegen_config()
        self.assertEqual(
            code,
            """torch.testing._internal.fake_config_module.e_bool = False
torch.testing._internal.fake_config_module.e_env_default = True
torch.testing._internal.fake_config_module.e_env_default_FALSE = False
torch.testing._internal.fake_config_module.e_env_default_str = '1234'
torch.testing._internal.fake_config_module.e_env_default_str_empty = ''
torch.testing._internal.fake_config_module.e_env_force = True""",
        )

    def test_codegen_config_function(self):
        import logging
        import warnings

        config3.e_list = [print, warnings.warn, logging.warn]
        config3.e_set = {print}
        config3.e_func = warnings.warn
        code = config3.codegen_config()
        self.assertIn("import _warnings", code)
        self.assertIn("import logging", code)
        self.assertIn(
            """torch.testing._internal.fake_config_module3.e_list = ['print', '_warnings.warn', 'logging.warn']
torch.testing._internal.fake_config_module3.e_set = { print }
torch.testing._internal.fake_config_module3.e_func = _warnings.warn""",
            code,
        )

    def test_get_hash(self):
        hash_value = b"#d\x8b\xd3\xbc'\xf5\x0c\xcd\xb6\x87zDw6g"

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            self.assertEqual(
                config.get_hash(),
                hash_value,
            )
            # Test cached value
            self.assertEqual(
                config.get_hash(),
                hash_value,
            )
            self.assertEqual(
                config.get_hash(),
                hash_value,
            )

        config._hash_cache_var.set(b"fake")
        self.assertEqual(config.get_hash(), b"fake")

        config.e_bool = False
        self.assertNotEqual(
            config.get_hash(),
            hash_value,
        )
        config.e_bool = True

        # Test ignored values
        config.e_compile_ignored = False
        self.assertEqual(
            config.get_hash(),
            hash_value,
        )

    def test_compile_ignored_keys(self):
        self.assertEqual(config._compile_ignored_keys, {"e_compile_ignored"})
        self.assertEqual(config2._compile_ignored_keys, set())

    def test_dict_copy_semantics(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            p = config.shallow_copy_dict()
            p2 = config.to_dict()

        self.assertDictEqual(
            p,
            {
                "e_bool": True,
                "e_dict": {1: 2},
                "e_float": 1.0,
                "e_int": 1,
                "e_list": [1],
                "e_none": None,
                "e_set": {1},
                "e_string": "string",
                "e_tuple": (1,),
                "nested.e_bool": True,
                "e_ignored": True,
                "_e_ignored": True,
                "e_compile_ignored": True,
                "_cache_config_ignore_prefix": ["magic_cache_config"],
                "_save_config_ignore": ["e_ignored"],
                "magic_cache_config_ignored": True,
                "e_config": True,
                "e_jk": True,
                "e_jk_false": False,
                "e_env_default": True,
                "e_env_default_FALSE": False,
                "e_env_default_str": "1234",
                "e_env_default_str_empty": "",
                "e_env_force": True,
                "e_optional": True,
                "e_deprecated": True,
                "e_not_deprecated": False,
            },
        )
        self.assertEqual(
            p2,
            {
                "e_bool": True,
                "e_dict": {1: 2},
                "e_float": 1.0,
                "e_int": 1,
                "e_list": [1],
                "e_none": None,
                "e_set": {1},
                "e_string": "string",
                "e_tuple": (1,),
                "nested.e_bool": True,
                "e_ignored": True,
                "_e_ignored": True,
                "e_compile_ignored": True,
                "_cache_config_ignore_prefix": ["magic_cache_config"],
                "_save_config_ignore": ["e_ignored"],
                "magic_cache_config_ignored": True,
                "e_config": True,
                "e_jk": True,
                "e_jk_false": False,
                "e_env_default": True,
                "e_env_default_FALSE": False,
                "e_env_default_str": "1234",
                "e_env_default_str_empty": "",
                "e_env_force": True,
                "e_optional": True,
                "e_deprecated": True,
                "e_not_deprecated": False,
            },
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            p3 = config.get_config_copy()

        self.assertEqual(
            p3,
            {
                "e_bool": True,
                "e_dict": {1: 2},
                "e_float": 1.0,
                "e_int": 1,
                "e_list": [1],
                "e_none": None,
                "e_set": {1},
                "e_string": "string",
                "e_tuple": (1,),
                "nested.e_bool": True,
                "e_ignored": True,
                "_e_ignored": True,
                "e_compile_ignored": True,
                "_cache_config_ignore_prefix": ["magic_cache_config"],
                "_save_config_ignore": ["e_ignored"],
                "magic_cache_config_ignored": True,
                "e_config": True,
                "e_jk": True,
                "e_jk_false": False,
                "e_env_default": True,
                "e_env_default_FALSE": False,
                "e_env_default_str": "1234",
                "e_env_default_str_empty": "",
                "e_env_force": True,
                "e_optional": True,
                "e_deprecated": True,
                "e_not_deprecated": False,
            },
        )

        # Shallow + deep copy semantics
        config.e_dict[2] = 3
        self.assertEqual(p["e_dict"], {1: 2})
        self.assertEqual(p2["e_dict"], {1: 2})
        self.assertEqual(p3["e_dict"], {1: 2})

    def test_patch(self):
        self.assertTrue(config.e_bool)
        with config.patch("e_bool", False):
            self.assertFalse(config.e_bool)
        self.assertTrue(config.e_bool)
        with config.patch(e_bool=False):
            self.assertFalse(config.e_bool)
        self.assertTrue(config.e_bool)
        with self.assertRaises(AssertionError):
            with config.patch("does_not_exist"):
                pass

    def _assert_patch_reentrant_across_threads(self, fn):
        barrier = threading.Barrier(2, timeout=5)
        errors: queue.SimpleQueue[str] = queue.SimpleQueue()

        def worker():
            try:
                fn(barrier)
            except Exception as e:
                errors.put(repr(e))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        error_messages = []
        while True:
            try:
                error_messages.append(errors.get_nowait())
            except queue.Empty:
                break

        self.assertFalse(
            error_messages,
            lambda msg: f"{msg}\nconcurrent patch usage failed: {error_messages}",
        )
        self.assertTrue(config.e_bool)

    def test_patch_context_manager_is_reentrant_across_threads(self):
        patcher = config.patch(e_bool=False)

        def fn(barrier):
            with patcher:
                self.assertFalse(config.e_bool)
                barrier.wait()
                self.assertFalse(config.e_bool)

        self._assert_patch_reentrant_across_threads(fn)

    def test_patch_context_manager_is_reentrant_when_nested(self):
        patcher = config.patch(e_bool=False)

        with patcher:
            self.assertFalse(config.e_bool)
            with patcher:
                self.assertFalse(config.e_bool)
            self.assertFalse(config.e_bool)

        self.assertTrue(config.e_bool)

    def test_patch_decorator_is_reentrant_across_threads(self):
        @config.patch(e_bool=False)
        def fn(barrier):
            self.assertFalse(config.e_bool)
            barrier.wait()
            self.assertFalse(config.e_bool)

        self._assert_patch_reentrant_across_threads(fn)

    def test_make_closur_patcher(self):
        revert = config._make_closure_patcher(e_bool=False)()
        self.assertFalse(config.e_bool)
        revert()
        self.assertTrue(config.e_bool)

    def test_make_closure_patcher_is_reusable(self):
        change_fn = config._make_closure_patcher(e_bool=False, e_int=42)
        for before in (1, 2):
            config.e_int = before
            revert_outer = change_fn()
            config.e_int = 7
            revert_inner = change_fn()
            self.assertEqual((config.e_bool, config.e_int), (False, 42))
            revert_inner()
            self.assertEqual((config.e_bool, config.e_int), (False, 7))
            revert_outer()
            self.assertEqual((config.e_bool, config.e_int), (True, before))
            self.assertTrue(config._is_default("e_bool"))
        with self.assertRaises(KeyError):
            config._make_closure_patcher(does_not_exist=True)()

    def test_unittest_patch(self):
        with patch("torch.testing._internal.fake_config_module.e_bool", False):
            with patch("torch.testing._internal.fake_config_module.e_bool", False):
                self.assertFalse(config.e_bool)
            # unittest.mock has some very weird semantics around deletion of attributes when undoing patches
            self.assertFalse(config.e_bool)
        self.assertTrue(config.e_bool)

    def test_bad_jk_type(self):
        with self.assertRaises(
            AssertionError,
            msg="AssertionError: justknobs only support booleans, thisisnotvalid is not a boolean",
        ):
            _ConfigEntry(Config(default="bad", justknob="fake_knob"), "test")

    def test_alias(self):
        self.assertFalse(config2.e_aliasing_bool)
        self.assertFalse(config.e_aliased_bool)
        with config2.patch(e_aliasing_bool=True):
            self.assertTrue(config2.e_aliasing_bool)
            self.assertTrue(config.e_aliased_bool)
        with config.patch(e_aliased_bool=True):
            self.assertTrue(config2.e_aliasing_bool)

    def test_patch_restores_unset_override(self):
        # Exiting a patch must not leave behind a user override equal to the
        # default; Dynamo guards on whether the override is set.
        with config.patch(e_bool=True):
            pass
        self.assertIs(config._config["e_bool"].user_override.get(), _UNSET_SENTINEL)

        target = config2._config["e_aliasing_bool"]
        self.assertIs(target.user_override.get(), _UNSET_SENTINEL)
        with config.patch(e_aliased_bool=False):
            pass
        self.assertIs(target.user_override.get(), _UNSET_SENTINEL)

    def test_patch_deprecation_error_applies_nothing(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaisesRegex(FutureWarning, "e_deprecated is deprecated"):
                with config.patch(e_bool=False, e_deprecated=False):
                    pass
        self.assertTrue(config.e_bool)

    def test_reference_is_default(self):
        t = config.e_dict
        self.assertTrue(config._is_default("e_dict"))
        t["a"] = "b"
        self.assertFalse(config._is_default("e_dict"))

    def test_invalid_config_int(self):
        with self.assertRaises(AssertionError):
            _ConfigEntry(
                Config(default=2, env_name_default="FAKE_DISABLE", value_type=int),
                "test",
            )

    def test_invalid_config_float(self):
        with self.assertRaises(AssertionError):
            _ConfigEntry(
                Config(default=2, env_name_force="FAKE_DISABLE", value_type=float),
                "test",
            )

    def test_deprecated_config(self):
        """Test that deprecated configs warn on access but still work normally."""
        config._config["e_deprecated"]._deprecation_warned = False

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Read access triggers warning
            self.assertTrue(config.e_deprecated)
            self.assertEqual(len(w), 1)
            self.assertTrue(issubclass(w[0].category, FutureWarning))
            msg = str(w[0].message)
            self.assertIn("e_deprecated", msg)
            self.assertIn("is no longer needed", msg)
            self.assertIn("will be removed in a future version of PyTorch", msg)

        # Write access also triggers warning
        config._config["e_deprecated"]._deprecation_warned = False
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            config.e_deprecated = False
            self.assertEqual(len(w), 1)
            self.assertFalse(config.e_deprecated)

        # Functionality still works: patch, multiple accesses, etc.
        config.e_deprecated = True
        with config.patch(e_deprecated=False):
            self.assertFalse(config.e_deprecated)
        self.assertTrue(config.e_deprecated)

    def test_deprecated_config_warn_once(self):
        """Test that deprecation warning is only issued once per config."""
        config._config["e_deprecated"]._deprecation_warned = False

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # First access
            _ = config.e_deprecated
            # Second access
            _ = config.e_deprecated
            config.e_deprecated = True  # Write - no warn
            _ = config.e_deprecated  # Read again - no warn
            self.assertEqual(len(w), 1)

    def test_deprecated_alias_config(self):
        """Test that aliased deprecated configs issue their own warning."""
        config._config["e_deprecated_alias"]._deprecation_warned = False

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            value = config.e_deprecated_alias
            # Comes from e_not_deprecated = False
            self.assertFalse(value)
            self.assertEqual(len(w), 1)
            self.assertIn("e_deprecated_alias", str(w[0].message))
            self.assertIn("use something else instead", str(w[0].message))

    def test_deprecated_alias_fields_from(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.assertTrue(config.nested_alias.e_bool)
            self.assertEqual(len(w), 1)
            self.assertIn("use nested.e_bool instead", str(w[0].message))

            config.nested_alias.e_bool = False
            self.assertFalse(config.nested.e_bool)
            config.nested.e_bool = True
            self.assertTrue(config.nested_alias.e_bool)
            with config.patch({"nested_alias.e_bool": False}):
                self.assertFalse(config.nested.e_bool)
            self.assertTrue(config.nested.e_bool)
            with patch.object(config.nested_alias, "e_bool", False):
                self.assertFalse(config.nested.e_bool)
            self.assertTrue(config.nested_alias.e_bool)
            self.assertEqual(len(w), 1)
        self.assertNotIn("nested_alias.e_bool", config.get_config_copy())

    def test_no_warnings_for_normal_user_code(self):
        """Test that normal user operations don't produce deprecation warnings."""
        import torch

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Simple user code - compile and run a function
            @torch.compile(backend="eager")
            def fn(x):
                return x + 1

            _ = fn(torch.ones(3))

            # No deprecation warnings should be issued from config system
            deprecation_warnings = [
                warning
                for warning in w
                if issubclass(warning.category, FutureWarning)
                and "deprecated" in str(warning.message).lower()
                and "config" in str(warning.message).lower()
            ]
            self.assertEqual(
                len(deprecation_warnings),
                0,
                lambda msg: f"{msg}\nUnexpected config deprecation warnings: {[str(x.message) for x in deprecation_warnings]}",
            )

    def test_patch_then_global(self):
        self.assertTrue(config.e_bool)
        with config.patch(e_bool=False):
            self.assertFalse(config.e_bool)

        config.e_bool = False
        self.assertFalse(config.e_bool)

    def test_is_default_patch(self):
        self.assertTrue(config.e_bool)
        with config.patch(e_bool=False):
            self.assertFalse(config._is_default("e_bool"))

    def test_save_restore_user_overrides(self):
        config.e_list = [1, 2]
        saved = config._save_user_overrides()
        config.e_bool = False
        config.e_list.append(3)
        config._restore_user_overrides(saved)
        self.assertTrue(config.e_bool)
        self.assertEqual(config.e_list, [1, 2])
        override = config._config["e_env_default"].user_override
        self.assertIs(override.get(), _UNSET_SENTINEL)

    def test_dict_patch(self):
        self.assertTrue(config.e_bool)
        with config.patch(e_bool=False):
            d = config._get_dict()
            self.assertFalse(d["e_bool"])

    def test_set_in_patch(self):
        self.assertEqual(config.e_int, 1)
        with config.patch(e_int=2):
            self.assertEqual(config.e_int, 2)
            config.e_int = 3
            self.assertEqual(config.e_int, 3)
        # Exiting the patch resets e_int to 1, losing the fact that we explicitly set it to 4 - see ConfigModule._do_setattr
        self.assertEqual(config.e_int, 1)

    def test_nested_patch(self):
        self.assertEqual(config.e_int, 1)
        self.assertEqual(config.e_string, "string")
        with config.patch(e_int=2, e_string="inner"):
            self.assertEqual(config.e_int, 2)
            self.assertEqual(config.e_string, "inner")
            with config.patch(e_int=3):
                self.assertEqual(config.e_int, 3)
                self.assertEqual(config.e_string, "inner")
                config.e_int = 4
                self.assertEqual(config.e_int, 4)
            self.assertEqual(config.e_int, 2)
        self.assertEqual(config.e_int, 1)
        self.assertEqual(config.e_string, "string")

    def test_get_dict_readonly_values_caching(self):
        """readonly_values=True should return cached results on repeated calls."""
        d1 = config._get_dict(readonly_values=True)
        d2 = config._get_dict(readonly_values=True)
        self.assertEqual(d1, d2)

    def test_config_copy_readonly_values(self):
        """The cached copies match the uncached ones, also after a config changed."""
        for copy in (config.get_config_copy, config.get_serializable_config_copy):
            for value in (1, 42):
                config.e_int = value
                self.assertEqual(copy(readonly_values=True), copy())
                self.assertEqual(copy(readonly_values=True)["e_int"], value)

    def test_get_dict_readonly_values_cache_invalidation(self):
        """Mutating a config key should be reflected in subsequent cached calls."""
        d1 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 1)
        config.e_int = 42
        d2 = config._get_dict(readonly_values=True)
        self.assertEqual(d2["e_int"], 42)

    def test_get_dict_readonly_values_does_not_mutate_prior_result(self):
        """Mutating config after a cached call should not affect the prior result."""
        d1 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 1)
        config.e_int = 42
        d2 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 1)
        self.assertEqual(d2["e_int"], 42)

    def test_get_dict_readonly_values_multiple_cache_keys(self):
        """Different filter arguments should produce independent cached results."""
        d_all = config._get_dict(readonly_values=True)
        d_filtered = config._get_dict(ignored_keys=["e_int"], readonly_values=True)
        self.assertIn("e_int", d_all)
        self.assertNotIn("e_int", d_filtered)

        # Mutate and verify both cache entries update correctly
        config.e_string = "changed"
        d_all2 = config._get_dict(readonly_values=True)
        d_filtered2 = config._get_dict(ignored_keys=["e_int"], readonly_values=True)
        self.assertEqual(d_all2["e_string"], "changed")
        self.assertEqual(d_filtered2["e_string"], "changed")

    def test_get_dict_readonly_values_full_dirty_clears_cache(self):
        """Exceeding the dirty keys cap should trigger a full cache rebuild."""
        config._get_dict(readonly_values=True)
        # Mutate more distinct keys than the cap to force fully dirty state.
        all_keys = [k for k in config._config if config._config[k].alias is None]
        self.assertGreater(len(all_keys), config._GET_DICT_DIRTY_KEYS_CAP)
        for key in all_keys[: config._GET_DICT_DIRTY_KEYS_CAP + 1]:
            setattr(config, key, config._config[key].default)
        self.assertIsNone(config._get_dict_dirty_keys_var.get())
        d = config._get_dict(readonly_values=True)
        self.assertIsNotNone(d)

    def test_get_dict_non_readonly_ignores_cache(self):
        """Non-readonly calls should not use or pollute the cache."""
        d1 = config._get_dict(readonly_values=False)
        self.assertIsNone(config._get_dict_cache_var.get())
        config.e_int = 42
        d2 = config._get_dict(readonly_values=False)
        self.assertEqual(d2["e_int"], 42)
        self.assertEqual(d1["e_int"], 1)

    def test_get_dict_cache_not_poisoned_by_caller_mutation(self):
        """Mutating a returned dict must not affect subsequent cached calls."""
        d1 = config._get_dict(readonly_values=True)
        d1["e_int"] = 999
        d2 = config._get_dict(readonly_values=True)
        self.assertEqual(d2["e_int"], 1)

    def test_get_dict_cache_invalidated_by_delattr(self):
        """Deleting a config key should invalidate the cache."""
        config.e_int = 42
        d1 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 42)
        del config.e_int
        d2 = config._get_dict(readonly_values=True)
        # __delattr__ resets user_override, so the default is returned
        self.assertEqual(d2["e_int"], 1)

    def test_get_dict_cache_invalidated_by_patch(self):
        """Config changes via patch() should be reflected in cached results."""
        d1 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 1)
        with config.patch(e_int=42):
            d2 = config._get_dict(readonly_values=True)
            self.assertEqual(d2["e_int"], 42)
        d3 = config._get_dict(readonly_values=True)
        self.assertEqual(d3["e_int"], 1)

    def test_get_dict_cache_invalidated_by_closure_patcher(self):
        """Config changes via _make_closure_patcher should be reflected in cached results."""
        d1 = config._get_dict(readonly_values=True)
        self.assertEqual(d1["e_int"], 1)
        change_fn = config._make_closure_patcher(e_int=42)
        revert = change_fn()
        try:
            d2 = config._get_dict(readonly_values=True)
            self.assertEqual(d2["e_int"], 42)
        finally:
            revert()
        d3 = config._get_dict(readonly_values=True)
        self.assertEqual(d3["e_int"], 1)

    def test_closure_patcher_invalidates_all_options(self):
        """Every use of a patcher should be reflected in the hash and cached results."""
        change_fn = config._make_closure_patcher(e_int=42, e_bool=False)
        base, base_hash = config._get_dict(readonly_values=True), config.get_hash()
        for _ in range(3):
            revert = change_fn()
            patched = config._get_dict(readonly_values=True)
            self.assertEqual((patched["e_int"], patched["e_bool"]), (42, False))
            self.assertNotEqual(config.get_hash(), base_hash)
            revert()
            self.assertEqual(config._get_dict(readonly_values=True), base)
            self.assertEqual(config.get_hash(), base_hash)
        # As with other changes, too many changed keys drop the cached results.
        others = [key for key in base if key not in ("e_int", "e_bool", "e_float")]
        for key in others[: config._GET_DICT_DIRTY_KEYS_CAP - 2]:
            config._mark_get_dict_dirty(key)
        self.assertEqual(
            len(config._get_dict_dirty_keys_var.get()), config._GET_DICT_DIRTY_KEYS_CAP
        )
        config._make_closure_patcher(e_float=2.0)()()
        self.assertIsNone(config._get_dict_dirty_keys_var.get())

    def test_get_hash_per_thread_isolation(self):
        """Each thread should compute its own hash based on its own config values."""
        import threading

        base_hash = config.get_hash()

        thread_hash = [None]
        error = [None]

        def thread_fn():
            try:
                config.e_int = 999
                thread_hash[0] = config.get_hash()
            except Exception as e:
                error[0] = e

        t = threading.Thread(target=thread_fn)
        t.start()
        t.join()
        if error[0] is not None:
            raise error[0]

        # The main thread's hash should be unchanged (e_int still at default)
        self.assertEqual(config.get_hash(), base_hash)
        # The child thread should have gotten a different hash
        self.assertNotEqual(thread_hash[0], base_hash)

    def test_hash_dirty_on_setattr(self):
        """Direct config assignment should mark the hash dirty."""
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        config.e_int = 42
        self.assertTrue(config._hash_dirty_var.get())

    def test_hash_dirty_on_delattr(self):
        """Deleting a config key should mark the hash dirty."""
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        del config.e_int
        self.assertTrue(config._hash_dirty_var.get())

    def test_hash_dirty_on_patch(self):
        """Entering and exiting a patch should mark the hash dirty."""
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        with config.patch(e_int=42):
            self.assertTrue(config._hash_dirty_var.get())
            config.get_hash()
            self.assertFalse(config._hash_dirty_var.get())
        # Exiting the patch restores old values via __setattr__, which marks dirty
        self.assertTrue(config._hash_dirty_var.get())

    def test_hash_dirty_on_closure_patcher(self):
        """_make_closure_patcher should mark the hash dirty on apply and revert."""
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        change_fn = config._make_closure_patcher(e_int=42)
        revert = change_fn()
        self.assertTrue(config._hash_dirty_var.get())
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        revert()
        self.assertTrue(config._hash_dirty_var.get())

    def test_hash_dirty_on_load_config(self):
        """Loading a saved config should mark the hash dirty."""
        saved = config.save_config()
        config.get_hash()
        self.assertFalse(config._hash_dirty_var.get())
        config.load_config(saved)
        self.assertTrue(config._hash_dirty_var.get())


@instantiate_parametrized_tests
class TestConfigImplications(TestCase):
    def setUp(self):
        super().setUp()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            implied_config.patch(
                {
                    "mode": "default",
                    "enabled": False,
                    "nested.enabled": False,
                    "downstream": 0,
                    "conflict": False,
                    "unrelated": 1,
                }
            )
        )

    def _make_config(self, definitions):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = os.path.join(tmpdir.name, "config_module.py")
        with open(path, "w") as f:
            f.write(
                "from typing import Literal\n"
                "from torch.utils._config_module import Config\n" + definitions
            )
        name = f"implied_config_{os.path.basename(tmpdir.name)}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise AssertionError("expected a config module loader")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)
        install_config_module(module)
        return module

    def _make_lazy_module(self, owner, definitions):
        name = owner.__name__ + "_lazy"
        directory = os.path.dirname(owner.__file__)
        with open(os.path.join(directory, name + ".py"), "w") as f:
            f.write(
                "import sys\n"
                "from torch.utils._config_module import Config, install_config_module\n"
                + definitions
                + "\ninstall_config_module(sys.modules[__name__])\n"
            )
        self.addCleanup(sys.modules.pop, name, None)
        self.stack.enter_context(patch.object(sys, "path", [directory, *sys.path]))
        return name

    def test_nested_modes_restore_raw_values(self):
        entry = implied_config._config["nested.enabled"]
        entry.user_override.set(_UNSET_SENTINEL)
        with implied_config.patch({"mode": "strict", "nested.enabled": False}):
            self.assertTrue(implied_config.enabled)
            self.assertTrue(implied_config.nested.enabled)
            self.assertEqual(implied_config.downstream, 1)
            with implied_config.patch(mode="default"):
                self.assertFalse(implied_config.enabled)
                self.assertFalse(implied_config.nested.enabled)
                self.assertEqual(implied_config.downstream, 0)
            self.assertTrue(implied_config.enabled)
        self.assertIs(entry.user_override.get(), _UNSET_SENTINEL)

        @implied_config.patch(mode="strict", unrelated=2)
        def fail():
            self.assertTrue(implied_config.enabled)
            del implied_config.unrelated
            del implied_config.mode
            raise RuntimeError("test failure")

        with self.assertRaisesRegex(RuntimeError, "test failure"):
            fail()
        self.assertEqual(implied_config.mode, "default")
        self.assertEqual(implied_config.unrelated, 1)
        self.assertFalse(implied_config.enabled)

    @parametrize("nested", (False, True))
    def test_active_targets_preserve_assignments(self, nested):
        target = implied_config.nested if nested else implied_config
        key = "nested.enabled" if nested else "enabled"
        entry = implied_config._config[key]
        target.enabled = True
        with implied_config.patch(mode="strict"):
            before_hash = implied_config.get_hash()
            target.enabled = False
            self.assertTrue(target.enabled)
            self.assertIs(entry.user_override.get(), False)
            self.assertFalse(implied_config.save_config_portable()[key])
            self.assertNotEqual(implied_config.get_hash(), before_hash)
            with implied_config.patch(mode="default"):
                self.assertFalse(target.enabled)
            with implied_config.patch({key: True}):
                self.assertTrue(entry.user_override.get())
            self.assertIs(entry.user_override.get(), False)
        self.assertFalse(target.enabled)

    def test_implication_source_rejects_wrong_scalar_type(self):
        cfg = self._make_config(
            "enabled = Config(default=False, implies={True: {'flag': True}})\n"
            "level = Config(default=0, implies={1: {'verbose': True}})\n"
            "flag = False\nverbose = False"
        )
        with self.assertRaisesRegex(
            TypeError, "implication source enabled: expected bool"
        ):
            cfg.enabled = 1
        self.assertIs(cfg.enabled, False)
        with self.assertRaisesRegex(TypeError, "implication source level"):
            with cfg.patch(enabled=True, level=True):
                pass
        self.assertIs(cfg.enabled, False)
        self.assertIs(type(cfg.level), int)
        self.assertEqual(cfg.level, 0)
        with cfg.patch(enabled=True, level=1):
            self.assertTrue(cfg.flag)
            self.assertTrue(cfg.verbose)

    def test_literal_source_rejects_invalid_override(self):
        with self.assertRaisesRegex(TypeError, "implication source mode"):
            implied_config.mode = "bogus"
        self.assertEqual(implied_config.mode, "default")
        with self.assertRaisesRegex(TypeError, "implication source mode"):
            implied_config.load_config({"unrelated": 2, "mode": "bogus"})
        self.assertEqual(implied_config.unrelated, 1)
        self.assertEqual(implied_config.mode, "default")
        self.assertFalse(implied_config.enabled)

    def test_literal_source_preserves_unrecognized_default(self):
        cfg = self._make_config(
            "mode: Literal['default', 'strict'] = Config(\n"
            "    default='', implies={'strict': {'enabled': True}})\n"
            "enabled = False"
        )
        self.assertEqual(cfg.mode, "")
        self.assertFalse(cfg.enabled)
        with cfg.patch(mode="strict"):
            self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.mode, "")

    def test_source_subclass_is_rejected(self):
        class Mode(str):
            __slots__ = ()

        before = implied_config.save_config_portable(readonly_values=True)
        before_hash = implied_config.get_hash()
        with self.assertRaisesRegex(
            TypeError, "implication source mode requires a plain"
        ):
            implied_config.mode = Mode("strict")
        self.assertFalse(implied_config.enabled)
        self.assertEqual(
            implied_config.save_config_portable(readonly_values=True), before
        )
        self.assertEqual(implied_config.get_hash(), before_hash)

    @parametrize(
        "definitions, error, message",
        (
            (
                "mode = Config(default=False, implies=[])",
                TypeError,
                "implies must be a dictionary",
            ),
            (
                "mode = Config(default=False, implies={'strict': {'flag': True}})\nflag = False",
                TypeError,
                "invalid implication condition",
            ),
            (
                "mode = Config(default=False, implies={True: []})",
                TypeError,
                "targets.*must be a dictionary",
            ),
            (
                "mode = Config(default=False, implies={True: {1: True}})",
                TypeError,
                "targets must be dotted config names",
            ),
            (
                "mode = Config(default=False, implies={True: {'flag': True}})\nflag = Config(alias='missing.flag')",
                ValueError,
                "target flag cannot be an alias",
            ),
            (
                "mode = Config(alias='missing.flag', implies={True: {'flag': True}})\nflag = False",
                AssertionError,
                "if alias is set",
            ),
            (
                "mode = Config(default=False, implies={True: {'missing': True}})",
                ValueError,
                "target.*does not exist",
            ),
            (
                "mode = Config(default=False, implies={True: {'flag': 1}})\nflag = False",
                TypeError,
                "invalid implied value",
            ),
            (
                "a = Config(default=False, implies={True: {'b': True}})\nb = Config(default=False, implies={True: {'a': True}})",
                ValueError,
                "implication cycle",
            ),
        ),
    )
    def test_invalid_declarations(self, definitions, error, message):
        with self.assertRaisesRegex(error, message):
            self._make_config(definitions)

    def test_conflict_rollback(self):
        before = implied_config.get_config_copy()
        with self.assertRaisesRegex(ValueError, "conflicting.*enabled"):
            with implied_config.patch(mode="strict", conflict=True):
                pass
        self.assertEqual(implied_config.get_config_copy(), before)
        with implied_config.patch(mode="strict", conflict=False):
            revert = implied_config._make_closure_patcher(mode="default")()
            implied_config.conflict = True
            cached_hash = implied_config.get_hash()
            self.assertEqual(
                implied_config.save_config_portable(readonly_values=True)["mode"],
                "default",
            )
            with self.assertRaisesRegex(ValueError, "conflicting.*enabled"):
                revert()
            self.assertEqual(implied_config.mode, "strict")
            self.assertEqual(
                implied_config.save_config_portable(readonly_values=True)["mode"],
                "strict",
            )
            self.assertNotEqual(implied_config.get_hash(), cached_hash)

    def test_lazy_alias_changes_are_atomic(self):
        cfg = self._make_config(
            "a = Config(default=True, implies={True: {'flag': 1}})\n"
            "b = Config(default=False, implies={True: {'flag': 2}})\nflag = 0"
        )
        lazy_name = self._make_lazy_module(
            cfg,
            f"import {cfg.__name__} as owner\nobserved = owner.flag\n"
            "a = Config(alias=owner.__name__ + '.a')",
        )
        wrapper = self._make_config(
            f"a = Config(alias='{lazy_name}.a')\n"
            f"b = Config(alias='{cfg.__name__}.b')\nitems = []"
        )
        before_hash = cfg.get_hash()
        patcher = wrapper.patch(items=[1], b=True, a=False)
        self.assertNotIn(lazy_name, sys.modules)
        with patcher:
            self.assertEqual(sys.modules[lazy_name].observed, 1)
            self.assertEqual(cfg.flag, 2)
            self.assertEqual(cfg._get_dict_dirty_keys_var.get(), {"a", "b"})
            self.assertNotEqual(cfg.get_hash(), before_hash)
            with wrapper.patch(a=True, b=False):
                self.assertEqual(cfg.flag, 1)
            self.assertEqual(cfg.flag, 2)
        self.assertEqual(cfg.flag, 1)
        self.assertIs(wrapper._config["items"].user_override.get(), _UNSET_SENTINEL)
        with self.assertRaisesRegex(TypeError, "implication source b requires a plain"):
            with wrapper.patch(items=[1], b=object()):
                pass
        self.assertIs(wrapper._config["items"].user_override.get(), _UNSET_SENTINEL)
        self.assertEqual(cfg.get_hash(), before_hash)
        self.assertTrue(cfg.save_config_portable(readonly_values=True)["a"])
        self.assertIs(cfg._config["a"].user_override.get(), _UNSET_SENTINEL)

    def test_external_alias_snapshots_precede_reads_and_imports(self):
        cfg = self._make_config(
            "mode = Config(default=False, implies={True: {'flag': True}})\nflag = False"
        )
        ordinary = ModuleType(cfg.__name__ + "_ordinary")
        ordinary.value = 1

        def read_external(name):
            if name == "mirror":
                return cfg.mode or bool(wrapper.items)
            raise AttributeError(name)

        ordinary.__getattr__ = read_external
        sys.modules[ordinary.__name__] = ordinary
        self.addCleanup(sys.modules.pop, ordinary.__name__)
        lazy_name = self._make_lazy_module(
            cfg,
            f"import {ordinary.__name__} as ordinary\nordinary.value = 7\n"
            f"mode = Config(alias='{cfg.__name__}.mode')",
        )
        wrapper = self._make_config(
            f"external = Config(alias='{ordinary.__name__}.value')\n"
            f"mode = Config(alias='{lazy_name}.mode')\nitems = []\n"
            f"mirror = Config(alias='{ordinary.__name__}.mirror')"
        )
        with wrapper.patch(external=2, mode=True, items=[1], mirror=True):
            self.assertEqual(ordinary.value, 2)
            self.assertTrue(ordinary.mirror)
            self.assertTrue(cfg.flag)
        self.assertEqual(ordinary.value, 1)
        self.assertFalse(ordinary.mirror)
        self.assertFalse(cfg.flag)
        self.assertIs(wrapper._config["items"].user_override.get(), _UNSET_SENTINEL)

    @parametrize("alias_offset", (False, True))
    def test_external_alias_setters_observe_complete_config(self, alias_offset):
        class External(ModuleType):
            @property
            def mirror(self):
                return self.raw - cfg.offset

            @mirror.setter
            def mirror(self, value):
                self.writes.append(value)
                self.observed_flag = cfg.flag
                self.raw = value + cfg.offset
                self.observed_hash = cfg.get_hash()
                self.observed_items = cfg.items

        external = External("test_config_external_setter")
        external.raw = 0
        external.offset = 0
        external.writes = []
        with patch.dict(sys.modules, {external.__name__: external}):
            offset = (
                f"Config(alias='{external.__name__}.offset')" if alias_offset else "0"
            )
            cfg = self._make_config(
                "a = Config(default=False, implies={True: {'flag': 1}})\n"
                "b = Config(default=True, implies={True: {'flag': 2}})\n"
                f"flag = 0\noffset = {offset}\nitems = []\n"
                f"mirror = Config(alias='{external.__name__}.mirror')"
            )
            before_hash = cfg.get_hash()
            with cfg.patch(a=True, offset=1, items=[1], mirror=4, b=False):
                self.assertEqual(cfg.mirror, 4)
                self.assertEqual(external.observed_flag, 1)
                self.assertNotEqual(cfg.get_hash(), before_hash)
                self.assertEqual(external.observed_hash, cfg.get_hash())
            self.assertEqual(cfg.offset, 0)
            self.assertEqual(cfg.mirror, 0)
            self.assertEqual(external.observed_flag, 2)
            self.assertEqual(external.observed_hash, before_hash)
            self.assertEqual(external.observed_items, [])
            self.assertIs(cfg._config["items"].user_override.get(), _UNSET_SENTINEL)
            external.writes.clear()
            with self.assertRaisesRegex(ValueError, "conflicting.*flag"):
                with cfg.patch(a=True, mirror=4):
                    pass
            self.assertEqual(external.writes, [])
            self.assertEqual(cfg.get_hash(), before_hash)

    def test_alias_load_restores_raw_target_values(self):
        cfg = self._make_config(
            "a = Config(default=True, implies={True: {'flag': 1}})\n"
            "b = Config(default=False, implies={True: {'flag': 2}})\nflag = 0"
        )
        wrapper = self._make_config(
            f"a = Config(alias='{cfg.__name__}.a')\n"
            f"b = Config(alias='{cfg.__name__}.b')\n"
            f"flag = Config(alias='{cfg.__name__}.flag')"
        )
        with cfg.patch(flag=3):
            wrapper.load_config({"b": True, "a": False, "flag": 0})
            self.assertEqual(cfg.flag, 2)
            wrapper.load_config(pickle.dumps({"a": False, "b": False}))
            self.assertEqual(cfg.flag, 0)

    def test_ordinary_alias_import_order(self):
        cfg = self._make_config(
            "value = 1\nother = Config(alias=__name__ + '_lazy.value')"
        )
        lazy_name = self._make_lazy_module(
            cfg,
            f"import {cfg.__name__} as owner\nobserved = owner.value\n"
            "owner.value = 7\nvalue = 0",
        )
        with cfg.patch(value=2, other=3):
            self.assertEqual(cfg.value, 2)
            self.assertEqual(sys.modules[lazy_name].observed, 1)
        self.assertEqual(cfg.value, 1)
        sys.modules.pop(lazy_name)
        cfg.load_config({"value": 2, "other": 3})
        self.assertEqual(sys.modules[lazy_name].observed, 2)
        self.assertEqual(cfg.other, 3)

    @parametrize("overridden", (False, True))
    def test_alias_import_restores_prior_raw_value(self, overridden):
        cfg = self._make_config(
            "mode = Config(default=False, implies={True: {'flag': True}})\n"
            "flag = False\nvalue = 1\n"
            "other = Config(alias=__name__ + '_lazy.value')"
        )
        self._make_lazy_module(
            cfg, f"import {cfg.__name__} as owner\nowner.value = 7\nvalue = 0"
        )
        if overridden:
            cfg.value = 3
        before = cfg.value
        before_raw = cfg._config["value"].user_override.get()
        before_hash = cfg.get_hash()
        with cfg.patch(value=2, other=3):
            self.assertEqual(cfg.value, 2)
            self.assertEqual(cfg.other, 3)
        self.assertEqual(cfg.value, before)
        self.assertIs(cfg._config["value"].user_override.get(), before_raw)
        self.assertEqual(cfg.get_hash(), before_hash)

    def test_failed_cleanup_invalidates_cache(self):
        class RejectRestore(ModuleType):
            def __setattr__(self, name, value):
                if name == "flag" and value is False:
                    raise RuntimeError("cannot restore external flag")
                super().__setattr__(name, value)

        target = RejectRestore("test_config_alias_restore")
        target.__dict__["flag"] = False
        with patch.dict(sys.modules, {target.__name__: target}):
            cfg = self._make_config(
                "mode = Config(default=False, implies={True: {'flag': True}})\n"
                f"flag = False\nvalue = 0\nexternal = Config(alias='{target.__name__}.flag')"
            )
            before = cfg.get_hash()
            with self.assertRaisesRegex(RuntimeError, "cannot restore external flag"):
                with cfg.patch(value=1, external=True):
                    self.assertNotEqual(cfg.get_hash(), before)
                    self.assertEqual(
                        cfg.save_config_portable(readonly_values=True)["value"], 1
                    )
            self.assertEqual(cfg.value, 0)
            self.assertEqual(cfg.get_hash(), before)
            self.assertEqual(cfg.save_config_portable(readonly_values=True)["value"], 0)

    def test_serialization_preserves_raw_values(self):
        before_hash = implied_config.get_hash()
        with implied_config.patch(mode="strict", enabled=False):
            saved = implied_config.save_config_portable()
            self.assertFalse(saved["enabled"])
            self.assertFalse(saved["nested.enabled"])
            self.assertEqual(pickle.loads(implied_config.save_config()), saved)
            code = implied_config.codegen_config()
            active_hash = implied_config.get_hash()
            self.assertNotEqual(active_hash, before_hash)
        self.assertEqual(implied_config.get_hash(), before_hash)
        implied_config.load_config(saved)
        self.assertTrue(implied_config.enabled)
        self.assertEqual(implied_config.get_hash(), active_hash)
        implied_config.mode = "default"
        exec(code, {"torch": sys.modules["torch"]})
        self.assertEqual(implied_config.save_config_portable(), saved)
        implied_config.mode = "default"
        self.assertFalse(implied_config.enabled)

    def test_rule_metadata_participates_in_hash(self):
        import torch
        from torch._inductor.codecache import FxGraphCachePickler, FxGraphHashDetails
        from torch._inductor.codegen.common import custom_backend_codegen_configs

        configs = [
            self._make_config(
                f"mode = Config(default=True, implies={{True: {{'flag': {value}}}}})\nflag = False"
            )
            for value in (True, False)
        ]
        self.assertEqual(
            configs[0].save_config_portable(), configs[1].save_config_portable()
        )
        self.assertNotEqual(configs[0].flag, configs[1].flag)
        self.assertNotEqual(configs[0].get_hash(), configs[1].get_hash())
        cache_keys = []
        pickler = FxGraphCachePickler(torch.fx.GraphModule({}, torch.fx.Graph()))
        for cfg in configs:
            with patch.dict(custom_backend_codegen_configs, {"test_implications": cfg}):
                cache_keys.append(pickler.dumps(FxGraphHashDetails(None, [], {}, [])))
        self.assertNotEqual(*cache_keys)

    def test_justknob_resolution_is_lazy(self):
        with patch(
            "torch.utils._config_module.justknobs_check", side_effect=[True]
        ) as jk:
            cfg = self._make_config(
                "root = Config(default=False, justknob='test/root', implies={True: {'left': True, 'right': True}})\n"
                "left = Config(default=False, justknob='test/left', implies={True: {'flag': True}})\n"
                "right = Config(default=False, justknob='test/right', implies={True: {'flag': True}})\n"
                "flag = Config(default=False, justknob='test/flag')\nunrelated = 0"
            )
            jk.assert_not_called()
            self.assertTrue(cfg.flag)
            jk.assert_called_once_with(name="test/root", default=False)
            jk.reset_mock()
            jk.side_effect = [True]
            cfg._validate_active_implications()
            jk.assert_called_once_with(name="test/root", default=False)
            jk.reset_mock()
            jk.side_effect = None
            jk.return_value = False
            self.assertFalse(cfg.flag)
            self.assertEqual(jk.call_count, 4)
            jk.reset_mock()
            jk.side_effect = RuntimeError("unexpected JK read")
            with cfg.patch(), cfg.patch(unrelated=1):
                self.assertEqual(cfg.unrelated, 1)
            jk.assert_not_called()

    def test_live_justknob_updates_cache(self):
        import torch
        from torch._guards import tracing, TracingContext
        from torch._inductor.codecache import FxGraphCache
        from torch._inductor.codegen.common import custom_backend_codegen_configs
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        cfg = self._make_config(
            "mode = Config(default=False, justknob='test/mode', implies={True: {'flag': True}})\n"
            "flag = False"
        )
        graph = torch.fx.Graph()
        graph.output(None)
        module = torch.fx.GraphModule({}, graph)
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        with (
            patch(
                "torch.utils._config_module.justknobs_check", return_value=False
            ) as jk,
            patch.dict(custom_backend_codegen_configs, {"test_implications": cfg}),
            tracing(TracingContext(fake_mode)),
        ):
            before_hash = cfg.get_hash()
            before, info = FxGraphCache.prepare_key(module, [], {}, [], remote=False)
            self.assertIsNotNone(before, info)
            jk.reset_mock()
            jk.side_effect = [True]
            self.assertTrue(cfg.save_config_portable(readonly_values=True)["mode"])
            jk.assert_called_once()
            jk.side_effect = None
            jk.return_value = True
            after, info = FxGraphCache.prepare_key(module, [], {}, [], remote=False)
            self.assertIsNotNone(after, info)
            self.assertNotEqual(before, after)
            self.assertNotEqual(before_hash, cfg.get_hash())
            code = cfg.codegen_config()
            jk.return_value = False
            exec(code, {cfg.__name__: cfg})
            self.assertTrue(cfg.flag)

    @parametrize("kind", ("drop", "change", "filter"))
    def test_serialization_cannot_hide_sources(self, kind):
        definitions = {
            "drop": "def _cache_config_serializer(values):\n    values.pop('mode')\n",
            "change": "def _cache_config_serializer(values):\n    values['mode'] = 0\n",
            "filter": "_cache_config_ignore_prefix = ['mode']\n",
        }[kind]
        cfg = self._make_config(
            definitions
            + "mode = Config(default=False, implies={True: {'flag': True}})\nflag = False"
        )
        with self.assertRaisesRegex(
            ValueError, "source mode must be serialized unchanged"
        ):
            cfg.save_config_portable()

    def test_quoted_annotations(self):
        cfg = self._make_config(
            "mode: \"'str'\" = Config(default='default', implies={'strict': {'nested.flag': True}})\n"
            "class nested:\n    flag: 'bool' = False\n"
            "unrelated: 'UnresolvedType' = None"
        )
        with cfg.patch(mode="strict"):
            self.assertTrue(cfg.nested.flag)
        self.assertFalse(cfg.nested.flag)
        self.assertEqual(cfg.get_type("unrelated"), "UnresolvedType")


if __name__ == "__main__":
    run_tests()
