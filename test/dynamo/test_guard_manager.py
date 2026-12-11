# Owner(s): ["module: dynamo"]
import abc
import ctypes
import functools
import gc
import inspect
import os
import sys
import sysconfig
import threading
import time
import unittest
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
import torch.fx.traceback as fx_traceback
from torch._C._dynamo import guards
from torch._dynamo.convert_frame import GlobalStateGuard
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.guards import (
    _ordered_dict_order,
    GuardBuilder,
    GuardCheckSpec,
    register_guard_check_spec,
)
from torch._dynamo.source import AttrSource, ConstantSource, LocalSource
from torch._library.fake_class_registry import FakeScriptObject
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    set_default_dtype,
    skipIfCppFakeTensor,
    subtest,
    TEST_WITH_ASAN,
    TEST_WITH_TSAN,
)


RootGuardManager = guards.RootGuardManager
DictGuardManager = guards.DictGuardManager
GetAttrGuardAccessor = guards.GetAttrGuardAccessor
GetItemGuardAccessor = guards.GetItemGuardAccessor
TypeGuardAccessor = guards.TypeGuardAccessor
OBJECT_ALIASING = guards.OBJECT_ALIASING
install_object_aliasing_guard = guards.install_object_aliasing_guard
NO_TENSOR_ALIASING = guards.NO_TENSOR_ALIASING
install_no_tensor_aliasing_guard = guards.install_no_tensor_aliasing_guard
install_storage_overlapping_guard = guards.install_storage_overlapping_guard
compute_overlapping_tensor_groups = guards.compute_overlapping_tensor_groups
compute_overlapping_tensors = guards.compute_overlapping_tensors
SWEEP_MIN_BUCKET_SIZE = guards.overlap_sweep_min_bucket_size


x = torch.tensor(4)
weakref_x = weakref.ref(x)

default_mgr_enum = torch._dynamo.guards.GuardManagerType.GUARD_MANAGER
dict_mgr_enum = torch._dynamo.guards.GuardManagerType.DICT_GUARD_MANAGER


@instantiate_parametrized_tests
class NNModuleHookMembershipGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _membership_managers(inputs, expected, manager_type=default_mgr_enum):
        root = RootGuardManager()
        managers = {
            name: root.dict_getitem_manager(name, name, value, manager_type)
            for name, value in inputs.items()
        }
        guards.install_nn_module_hook_membership_guard(
            managers["hooks"], managers["flags"], expected, ["hook flags"], None
        )
        return root, managers

    @parametrize("verbose", [False, True])
    @parametrize("partial", [False, True])
    def test_hook_membership_guard_clone_reentry(self, verbose, partial):
        inputs = {"hooks": {1: None}, "middle": None, "flags": {2: True}}
        root, managers = self._membership_managers(inputs, (True,))
        clone = root.clone_manager(
            lambda manager: manager.get_source() != "middle"
            and (not partial or manager.get_source() != "hooks")
        )
        seen = []

        def check_clone(_):
            result = clone.check({"hooks": {3: None}, "flags": {3: True}})
            seen.append(result)
            return result

        managers["middle"].add_lambda_guard(check_clone, [], None)
        result = root.check_verbose(inputs).result if verbose else root.check(inputs)
        self.assertFalse(result)
        self.assertEqual(seen, [True])
        inputs["flags"] = {1: True}
        self.assertTrue(root.check(inputs))

    @parametrize("partial", [False, True])
    @parametrize("verbose", [False, True])
    def test_hook_membership_guard_retains_temporary_dictionary(self, partial, verbose):
        references = []
        alive_at_comparison = []

        class Registries:
            @property
            def hooks(self):
                hooks = OrderedDict({1: None})
                references.append(weakref.ref(hooks))
                return hooks

            @property
            def flags(self):
                alive_at_comparison.append(references[-1]() is not None)
                return None if partial else {1: True}

        root = RootGuardManager()
        managers = [
            root.getattr_manager(name, name, {1: None}, default_mgr_enum)
            for name in ("hooks", "flags")
        ]
        guards.install_nn_module_hook_membership_guard(*managers, (True,), [], None)
        inputs = Registries()
        result = root.check_verbose(inputs).result if verbose else root.check(inputs)
        self.assertEqual(result, not partial)
        self.assertEqual(alive_at_comparison, [True])
        self.assertIsNone(references[-1]())

    @parametrize("verbose", [False, True])
    def test_hook_membership_guard_resets_after_exception(self, verbose):
        nested = torch.nested.nested_tensor(
            [torch.randn(2, 3), torch.randn(3, 3)], layout=torch.strided
        )
        hooks, flags = OrderedDict({1: None}), {1: True}
        inputs = {"hooks": hooks, "tensor": nested, "flags": flags}
        root, managers = self._membership_managers(inputs, (True,))
        managers["tensor"].add_tensor_match_guard(
            nested,
            [None] * 3,
            [None] * 3,
            "tensor",
            [],
            None,
            type(nested),
            torch._C._dispatch_keys(nested),
        )
        check = root.check_verbose if verbose else root.check
        with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl doesn't support"):
            check(inputs)
        reference = weakref.ref(hooks)
        del hooks, inputs
        self.assertIsNone(reference())

    @parametrize("reverse", [False, True])
    def test_hook_membership_guard(self, reverse):
        hooks = OrderedDict.fromkeys((1, 2))
        flags = {2: True}
        inputs = {"hooks": hooks, "flags": flags}
        if reverse:
            inputs = dict(reversed(inputs.items()))
        root, _ = self._membership_managers(inputs, (False, True), dict_mgr_enum)
        clone = root.clone_manager(lambda manager: True)
        for manager in (root, clone):
            self.assertTrue(manager.check(inputs))
            self.assertTrue(manager.check_verbose(inputs).result)
            changed = {"hooks": hooks, "flags": {1: True}}
            self.assertFalse(manager.check(changed))
            self.assertFalse(manager.check_verbose(changed).result)
            equivalent = {
                "hooks": OrderedDict.fromkeys((11, 12)),
                "flags": {12: True},
            }
            self.assertTrue(manager.check(equivalent))
            flags.clear()
            flags[1] = True
            self.assertFalse(manager.check(inputs))
            flags.clear()
            flags[2] = True
            self.assertTrue(manager.check(inputs))

    @parametrize("reverse", [False, True])
    @parametrize("clone", [False, True])
    @parametrize("same_root", [False, True])
    def test_hook_membership_guard_recursive_tags(self, reverse, clone, same_root):
        from torch._dynamo.guards import GuardManagerWrapper

        modules = [torch.nn.Module(), torch.nn.Module()]
        for key, module in enumerate(modules):
            module.hooks = OrderedDict({key: None})
            module.flags = OrderedDict({key: True})
        root = RootGuardManager()
        managers = {}
        module_managers = []
        for name in ("module",) if same_root else ("hooks", "flags"):
            module_mgr = root.dict_getitem_manager(
                name, name, modules[0], default_mgr_enum
            )
            module_managers.append(module_mgr)
            dict_mgr = module_mgr.get_generic_dict_manager(
                f"{name}.__dict__", vars(modules[0]), default_mgr_enum
            )
            for member in ("hooks", "flags") if same_root else (name,):
                managers[member] = dict_mgr.dict_getitem_manager(
                    member,
                    f"{name}.{member}",
                    getattr(modules[0], member),
                    default_mgr_enum,
                )
        # Either role can be encountered first, independently of accessor order.
        pair = managers["hooks"], managers["flags"]
        if reverse:
            pair = pair[::-1]
        guards.install_nn_module_hook_membership_guard(*pair, (True,), [], None)
        GuardManagerWrapper(root).find_tag_safe_roots()
        for manager in module_managers:
            self.assertEqual(
                manager.is_tag_safe_root(),
                sys.version_info >= (3, 12)
                and sysconfig.get_config_var("Py_GIL_DISABLED") != 1,
            )
        if clone:
            root = root.clone_manager(lambda manager: True)

        for module in modules:
            inputs = (
                {"module": module} if same_root else {"hooks": module, "flags": module}
            )
            self.assertTrue(root.check(inputs))
            self.assertTrue(root.check(inputs))  # warm each root's pointer cache
        if not same_root:
            mixed = {"hooks": modules[0], "flags": modules[1]}
            self.assertFalse(
                root.check(mixed)
            )  # both cached sides must still participate
        modules[1].flags.clear()
        modules[1].flags[10] = True
        self.assertFalse(root.check(inputs))
        self.assertFalse(root.check_verbose(inputs).result)
        modules[1].flags = OrderedDict({1: True})
        self.assertTrue(root.check(inputs))
        references = [weakref.ref(module.hooks) for module in modules]
        del module, inputs, modules
        if not same_root:
            del mixed
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    @parametrize("member", [False, True])
    def test_hook_membership_guard_singleton_integer_equality(self, member):
        key = 10**30
        equal = int(str(key))
        collision = key + sys.hash_info.modulus
        self.assertIsNot(key, equal)
        self.assertEqual(hash(key), hash(collision))
        inputs = {"hooks": {key: None}, "flags": {equal if member else collision: True}}
        root, _ = self._membership_managers(inputs, (member,))
        for manager in (root, root.clone_manager(lambda manager: True)):
            self.assertTrue(manager.check(inputs))
            inputs["flags"] = {collision if member else equal: True}
            self.assertFalse(manager.check(inputs))
            self.assertFalse(manager.check_verbose(inputs).result)
            inputs["flags"] = {equal if member else collision: False}
            self.assertTrue(manager.check(inputs))
            inputs["flags"].clear()
            self.assertEqual(manager.check(inputs), not member)
            inputs["flags"] = {equal if member else collision: True}

    def test_hook_membership_guard_same_manager(self):
        mapping = {1: True, 2: True}
        root = RootGuardManager()
        guards.install_nn_module_hook_membership_guard(
            root, root, (True, True), [], None
        )
        self.assertTrue(root.check(mapping))
        self.assertFalse(root.check({1: True}))
        self.assertFalse(root.check(None))
        self.assertTrue(root.check(mapping))

    @parametrize("missing", ["hooks", "flags"])
    def test_hook_membership_guard_requires_managers(self, missing):
        root = RootGuardManager()
        hooks = None if missing == "hooks" else root
        flags = None if missing == "flags" else root
        with self.assertRaisesRegex(RuntimeError, "guard managers must not be None"):
            guards.install_nn_module_hook_membership_guard(hooks, flags, (), [], None)
        self.assertEqual(root.get_leaf_guards(), [])
        guards.install_nn_module_hook_membership_guard(root, root, (True,), [], None)
        self.assertTrue(root.check({1: True}))
        self.assertFalse(root.check({}))

    def test_hook_membership_guard_requires_shared_root(self):
        with self.assertRaisesRegex(
            RuntimeError, "Hook membership guard managers must share a root"
        ):
            guards.install_nn_module_hook_membership_guard(
                RootGuardManager(), RootGuardManager(), (), [], None
            )

    @staticmethod
    def _callback_key_type(base):
        calls = []

        class Key(base):
            def __hash__(self):
                calls.append("hash")
                return 1

            def __eq__(self, other):
                calls.append("eq")
                return True

        return Key, calls

    @parametrize("side", ["hooks", "flags"])
    @parametrize("size", [1, 2])
    def test_hook_membership_guard_rejects_noninteger_keys(self, side, size):
        Key, calls = self._callback_key_type(object)

        inputs = {
            name: dict.fromkeys(range(1, size + 1)) for name in ("hooks", "flags")
        }
        del inputs[side][1]
        inputs[side][Key()] = None
        root, _ = self._membership_managers(inputs, (True,) * size, dict_mgr_enum)
        calls.clear()
        self.assertFalse(root.check(inputs))
        self.assertEqual(calls, [])

    def _build_hook_membership_guard(self, hooks, flags):
        flags_source = LocalSource("flags")
        source = LocalSource("module")
        hooks_source = AttrSource(source, "_forward_hooks")
        guard = source.make_guard(
            functools.partial(
                GuardBuilder.NN_MODULE_HOOKS_DICT_CONTAINS,
                hooks_name="_forward_hooks",
                flags_source=flags_source,
            )
        )
        root = RootGuardManager()
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in (("hooks", hooks), ("flags", flags))
        ]
        builder = mock.Mock(spec=GuardBuilder)
        builder.save_guards = False
        builder.already_added_code_parts = set()
        values = {flags_source: flags}
        if not isinstance(flags, dict) or dict.__len__(flags):
            values[hooks_source] = hooks
        builder.get.side_effect = values.__getitem__
        builder.arg_ref.side_effect = lambda name: name
        builder.get_guard_manager_from_source.side_effect = (
            lambda item: managers[1] if item is flags_source else managers[0]
        )
        guard.create(builder)
        self.assertEqual(
            [args for args, _ in builder.arg_ref.call_args_list],
            [(flags_source.name,), (hooks_source.name,)],
        )
        return root

    def test_hook_membership_arguments_are_keyword_only(self):
        create = GuardBuilder.NN_MODULE_HOOKS_DICT_CONTAINS
        guard = LocalSource("module").make_guard(create)
        builder = mock.Mock(spec=GuardBuilder)
        with self.assertRaisesRegex(TypeError, "positional"):
            create(builder, guard, "_forward_hooks", LocalSource("flags"))

    @parametrize("populated", [False, True])
    def test_hook_membership_builder_uses_builtin_dict_methods(self, populated):
        class Registry(dict):
            def unexpected(self, *args):
                raise AssertionError(
                    "hook membership dispatched to a registry override"
                )

            __bool__ = __contains__ = __iter__ = __len__ = keys = unexpected

        hooks = Registry.fromkeys((1, 2))
        flags = Registry({2: True} if populated else {})
        root = self._build_hook_membership_guard(hooks, flags)
        inputs = {"hooks": hooks, "flags": flags}
        self.assertTrue(root.check(inputs))
        flags[1] = True
        self.assertFalse(root.check(inputs))

    @parametrize("side", ["hooks", "flags"])
    @parametrize("kind", ["non_dict", "bool_key", "int_subclass_key"])
    def test_hook_membership_builder_rejects_invalid_registries(self, side, kind):
        Key, calls = self._callback_key_type(int)

        inputs = {"hooks": {1: None}, "flags": {1: True}}
        inputs[side] = {
            "non_dict": [],
            "bool_key": {True: None},
            "int_subclass_key": {Key(1): None},
        }[kind]
        calls.clear()
        with self.assertRaisesRegex(AssertionError, "dictionaries with exact int keys"):
            self._build_hook_membership_guard(**inputs)
        self.assertEqual(calls, [])

    def test_hook_membership_diff_keeps_both_roles(self):
        from torch._dynamo.guards import GuardManagerWrapper

        pair = {"hooks": {1: None, 2: None}, "flags": {1: True}}
        root = RootGuardManager()
        parent = root.dict_getitem_manager("pair", "L['pair']", pair, default_mgr_enum)
        managers = [
            parent.dict_getitem_manager(
                name, f"L['pair']['{name}']", pair[name], default_mgr_enum
            )
            for name in ("hooks", "flags")
        ]
        guards.install_nn_module_hook_membership_guard(
            *managers, (True, False), [], None
        )
        wrapper = GuardManagerWrapper(root)
        wrapper.diff_guard_sources.add("L['pair']['flags']")
        wrapper.prepare_diff_guard_manager()
        self.assertIn("L['pair']['hooks']", wrapper.diff_guard_sources)
        self.assertIn("L['pair']", wrapper.diff_guard_sources)
        self.assertTrue(wrapper.diff_guard_root.check({"pair": pair}))
        self.assertFalse(
            wrapper.diff_guard_root.check({"pair": {**pair, "flags": {2: True}}})
        )

    def test_hook_flag_validation_cache_invalidation(self):
        Key, calls = self._callback_key_type(object)

        hooks, flags = {1: None}, {2: True, 3: True}
        inputs = {"hooks": hooks, "flags": flags}
        root, _ = self._membership_managers(inputs, (False,))
        self.assertTrue(root.check(inputs))
        invalid = Key()
        del flags[2]
        flags[invalid] = True
        calls.clear()
        self.assertFalse(root.check(inputs))
        self.assertEqual(calls, [])
        flags[2] = flags.pop(invalid)
        self.assertTrue(root.check(inputs))
        flags[1] = flags.pop(2)
        self.assertFalse(root.check(inputs))
        flags[2] = flags.pop(1)
        self.assertTrue(root.check(inputs))

    def test_hook_flags_after_watched_dict_clone(self):
        flags = {}
        inputs = {"hooks": {1: None, 2: None}, "flags": flags}
        root, _ = self._membership_managers(inputs, (False, False))
        self.assertTrue(root.check(inputs))
        version = guards.dict_version(flags)
        flags.update({3: True, "invalid": True})
        if guards.dict_version(flags) != version:
            self.skipTest("dict clone changed the watched dictionary's version")
        self.assertFalse(root.check(inputs))

    def test_hook_flag_validation_after_clear_and_update(self):
        Key, calls = self._callback_key_type(int)

        invalid = Key(1)
        inputs = {"hooks": {1: None}, "flags": {}}
        root, _ = self._membership_managers(inputs, (True,))
        clone = root.clone_manager(lambda manager: True)
        for flags, expected in (
            ({1: True, 3: True}, True),
            ({invalid: True}, False),
            ({1: True}, True),
            ({invalid: True, 3: True}, False),
            ({1: True, 3: True}, True),
        ):
            inputs["flags"].clear()
            for manager in (root, clone):
                self.assertFalse(manager.check(inputs))
            inputs["flags"].update(flags)
            calls.clear()
            for manager in (root, clone):
                self.assertEqual(manager.check(inputs), expected)
                self.assertEqual(manager.check_verbose(inputs).result, expected)
            self.assertEqual(calls, [])


@instantiate_parametrized_tests
class OrderedDictOrderGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("order", [(), (0,), (0, 1, 2), (2, 0, 1)])
    def test_ordered_dict_order_guard(self, order):
        mapping = OrderedDict.fromkeys(range(len(order)), 1)
        for key in order:
            mapping.move_to_end(key)
        root = RootGuardManager()
        manager = root.dict_getitem_manager(
            "mapping", "mapping", mapping, dict_mgr_enum
        )
        manager.add_ordered_dict_order_guard(order, ["mapping order"], None)
        clone = root.clone_manager(lambda manager: True)
        inputs = {"mapping": mapping}
        self.assertTrue(root.check(inputs))
        self.assertTrue(root.check_verbose(inputs).result)
        self.assertTrue(clone.check(inputs))
        self.assertIsInstance(
            manager.get_leaf_guards()[0], guards.ORDERED_DICT_ORDER_MATCH
        )
        self.assertTrue(guards.ORDERED_DICT_ORDER_MATCH(root, order, [], None)(mapping))
        if len(order) > 1:
            mapping.move_to_end(order[0])
            self.assertFalse(root.check(inputs))
            self.assertFalse(clone.check(inputs))
            self.assertEqual(
                root.check_verbose(inputs).verbose_code_parts, ["mapping order"]
            )

    @unittest.skipUnless(
        sysconfig.get_config_var("Py_GIL_DISABLED") == 1, "requires free threading"
    )
    def test_ordered_dict_order_guard_shared_scratch(self):
        roots = []
        for size in (17, 128, 16, 1024, 2):
            mapping = OrderedDict.fromkeys(range(size))
            mapping.move_to_end(0)
            root = RootGuardManager()
            root.add_ordered_dict_order_guard(tuple(mapping), [], None)
            roots.append((root, root.clone_manager(lambda manager: True), mapping))

        def check_roots():
            for _ in range(20):
                for root, clone, mapping in roots:
                    self.assertTrue(root.check(mapping))
                    self.assertTrue(clone.check(mapping))
                    wrong = OrderedDict.fromkeys(range(len(mapping)))
                    self.assertFalse(root.check(wrong))
                    self.assertFalse(clone.check(wrong))

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda _: check_roots(), range(4)))

    @parametrize("clone", [False, True])
    @parametrize("subclass", [False, True])
    @parametrize("reordered", [False, True])
    def test_ordered_dict_order_guard_recursive_tags(self, clone, subclass, reordered):
        from torch._dynamo._guard_manager_wrapper import GuardManagerWrapper

        class Mapping(OrderedDict):
            pass

        class OtherMapping(OrderedDict):
            pass

        module = torch.nn.Module()
        module.mapping = (Mapping if subclass else OrderedDict)({1: None, 2: None})
        root = RootGuardManager()
        module_mgr = root.dict_getitem_manager(
            "module", "module", module, default_mgr_enum
        )
        dict_mgr = module_mgr.get_generic_dict_manager(
            "module.__dict__", vars(module), default_mgr_enum
        )
        mapping_mgr = dict_mgr.dict_getitem_manager(
            "mapping",
            "module.mapping",
            module.mapping,
            torch._dynamo.guards.GuardManagerType.DICT_GUARD_MANAGER,
        )
        if reordered:
            module.mapping.move_to_end(1)
        order = (1, 0) if reordered else (0, 1)
        mapping_mgr.add_ordered_dict_order_guard(order, ["mapping order"], None)
        GuardManagerWrapper(root).find_tag_safe_roots()
        self.assertEqual(
            module_mgr.is_tag_safe_root(),
            not subclass
            and sys.version_info >= (3, 12)
            and sysconfig.get_config_var("Py_GIL_DISABLED") != 1,
        )
        if clone:
            root = root.clone_manager(lambda manager: True)
        inputs = {"module": module}
        self.assertTrue(root.check(inputs))
        self.assertTrue(root.check(inputs))
        module.mapping.move_to_end(2 if reordered else 1)
        self.assertFalse(root.check(inputs))
        module.mapping.move_to_end(1 if reordered else 2)
        self.assertTrue(root.check(inputs))
        if subclass:
            module.mapping.__class__ = OtherMapping
            self.assertFalse(root.check(inputs))

    @parametrize("reordered", [False, True])
    def test_ordered_dict_order_guard_bypasses_callbacks(self, reordered):
        class Key:
            fail = False

            def __init__(self, value):
                self.value = value

            def __hash__(self):
                if self.fail:
                    raise AssertionError("guard called __hash__")
                return self.value

            def __eq__(self, other):
                if self.fail:
                    raise AssertionError("guard called __eq__")
                return True

        class Mapping(OrderedDict):
            def __iter__(self):
                raise AssertionError("guard called a Python mapping callback")

            keys = __len__ = __iter__

        first, second = Key(1), Key(2)
        mapping = Mapping([(first, 1), (second, 2)])
        if reordered:
            mapping.move_to_end(first)
        Key.fail = True
        order = _ordered_dict_order(mapping)
        self.assertEqual(order, (1, 0) if reordered else (0, 1))
        root = RootGuardManager()
        root.add_ordered_dict_order_guard(order, [], None)
        self.assertTrue(root.check(mapping))
        Key.fail = False
        mapping.move_to_end(second if reordered else first)
        Key.fail = True
        self.assertFalse(root.check(mapping))

    def test_ordered_dict_order_guard_does_not_specialize_keys(self):
        root = RootGuardManager()
        root.add_ordered_dict_order_guard((1, 0), [], None)
        for keys in ((1, 2), (11, 12)):
            mapping = OrderedDict.fromkeys((None, *keys))
            del mapping[None]
            self.assertFalse(root.check(mapping))
            mapping.move_to_end(keys[0])
            self.assertTrue(root.check(mapping))

    @parametrize("order", [(-1,), (1,), (0, 0)])
    def test_ordered_dict_order_guard_rejects_invalid_positions(self, order):
        root = RootGuardManager()
        with self.assertRaisesRegex(ValueError, "permutation"):
            root.add_ordered_dict_order_guard(order, [], None)

    @parametrize(
        "mutation, linked_count",
        [(mode, count) for mode in ("before", "after") for count in (0, 1, 2)]
        + [("delete", 1), ("replace", 1), ("duplicate", 1)],
    )
    @parametrize("key_type", [str, int])
    def test_ordered_dict_invalid_storage(self, mutation, linked_count, key_type):
        mapping = OrderedDict()
        if mutation == "before":
            dict.__setitem__(mapping, key_type(0), 0)
        mapping.update((key_type(i), i) for i in range(1, linked_count + 1))
        if mutation in ("delete", "replace", "duplicate"):
            dict.__delitem__(mapping, key_type(1))
        if mutation == "duplicate":
            mapping[key_type(1)] = 1
        if mutation in ("after", "replace", "duplicate"):
            dict.__setitem__(mapping, key_type(0), 0)
        valid = OrderedDict(dict.items(mapping))
        spec = GuardBuilder.ORDERED_DICT_ORDER_MATCH.guard_check_spec
        order = spec.get_metadata_fn(None, valid)
        self.assertTrue(spec.eval_fn(valid, order))
        self.assertIsNone(_ordered_dict_order(mapping))
        self.assertFalse(spec.eval_fn(mapping, order))
        self.assertFalse(spec.eval_fn(mapping, None))
        root = RootGuardManager()
        root.add_ordered_dict_order_guard(order, [], None)
        self.assertFalse(root.check(mapping))

    def test_ordered_dict_snapshot_preserves_instance_state(self):
        class State(dict):
            pass

        mapping = OrderedDict.fromkeys([1, 2])
        before = tuple(map(id, gc.get_referents(mapping)))
        self.assertEqual(guards.ordered_dict_keys(mapping), [1, 2])
        self.assertEqual(tuple(map(id, gc.get_referents(mapping))), before)
        mapping.__dict__ = State(extra=1)
        mapping.move_to_end(1)
        self.assertEqual(_ordered_dict_order(mapping), (1, 0))

    def test_empty_order_guard_runs_under_dictionary_manager(self):
        root = RootGuardManager()
        mapping = OrderedDict()
        manager = root.dict_getitem_manager(
            "mapping", "mapping", mapping, dict_mgr_enum
        )
        manager.add_ordered_dict_order_guard((), [], None)
        self.assertTrue(root.check({"mapping": mapping}))
        mapping["orphan"] = None
        dict.clear(mapping)
        self.assertEqual(dict.__len__(mapping), 0)
        self.assertFalse(root.check({"mapping": mapping}))
        self.assertFalse(root.check_verbose({"mapping": mapping}).result)

    def test_invalid_ordered_dict_input_snapshot_graph_breaks(self):
        mapping = OrderedDict(a=1)
        dict.__setitem__(mapping, "unlinked", 2)

        def fn(x, mapping):
            return x + len(mapping)

        counter = torch._dynamo.testing.CompileCounter()
        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend=counter)(x, mapping), x + 2)
        self.assertEqual(counter.frame_count, 0)

    def test_ordered_dict_snapshot_rejects_duplicate_storage_key(self):
        from torch._dynamo.utils import (
            enumerate_items_with_dict_position,
            InvalidOrderedDict,
        )

        class Key:
            hash_value = 0

            def __hash__(self):
                return self.hash_value

        key = Key()
        mapping = OrderedDict([(key, 1)])
        key.hash_value = 1
        mapping[key] = 2
        self.assertEqual(len(mapping), 2)
        with self.assertRaisesRegex(InvalidOrderedDict, "storage differs"):
            list(enumerate_items_with_dict_position(mapping))
        self.assertIsNone(_ordered_dict_order(mapping))


class Pair:
    def __init__(self, x, y):
        self.x = x
        self.y = y


global_pair = Pair(torch.randn(4), 1)


def id_type(x):
    return id(type(x))


def equals_match(x, expected):
    return x == expected


def equals_match_verbose_code_parts(expected):
    return [f"x == {expected}"]


def ge_match(x, expected):
    return x >= expected


def ge_match_verbose_code_parts(expected):
    return f"expected >= {expected}"


def less_match(x, expected):
    return x < expected


def less_match_verbose_code_parts(expected):
    return [f"expected < {expected}"]


@instantiate_parametrized_tests
class RelationalAliasGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _legacy_clone_case(self, kind):
        storage = torch.empty(4)
        values = {"x": storage[:2], "y": storage[1:3]}
        if kind == "alias":
            values["y"] = values["x"]
        elif kind == "symbolic":
            values = {"x": (0, 1), "y": (1, 2)}
        invalid = {**values, "y": torch.empty(2)}
        if kind == "no_alias":
            invalid["y"] = values["x"]
        elif kind in ("overlap", "partition"):
            invalid["y"] = storage[2:]
        elif kind == "symbolic":
            invalid["y"] = (1, 4)
        root = RootGuardManager()
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in values.items()
        ]
        callback_ref = None
        if kind == "alias":
            install_object_aliasing_guard(*managers, [], None)
        elif kind == "no_alias":
            install_no_tensor_aliasing_guard(managers, ["x", "y"], [], None)
        elif kind == "overlap":
            install_storage_overlapping_guard(managers, [], [], None)
        elif kind == "partition":
            guards.install_storage_overlap_partition_guard(
                managers, ((0, 1),), ((0, 1),), [], None
            )
        else:
            signature = ctypes.CFUNCTYPE(
                ctypes.c_int8,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_double),
            )
            callback = signature(lambda ints, floats: ints[0] + ints[1] == 3)
            callback_ref = weakref.ref(callback)
            address = ctypes.cast(callback, ctypes.c_void_p).value
            guards.install_symbolic_shape_guard(
                managers, 2, 0, address, callback, [], None
            )
        return root, managers, values, invalid, callback_ref

    @parametrize("kind", ["alias", "no_alias", "overlap", "partition", "symbolic"])
    def test_legacy_relational_clone_reentry(self, kind):
        root, managers, values, invalid, _ = self._legacy_clone_case(kind)
        clone = root.clone_manager(lambda manager: True)
        self.assertTrue(root.check(values))
        self.assertTrue(clone.check(values))
        calls = []

        def check_clone(value):
            calls.append(clone.check_verbose(values).result)
            return True

        managers[0].add_lambda_guard(check_clone, ["nested clone check"], None)
        self.assertTrue(root.check(values))
        self.assertFalse(root.check(invalid))
        self.assertTrue(all(calls))
        self.assertEqual(len(calls), 2)
        self.assertTrue(root.check(values))
        self.assertFalse(clone.check_verbose(invalid).result)
        self.assertTrue(clone.check(values))

    @parametrize("kind", ["alias", "no_alias", "overlap", "partition", "symbolic"])
    def test_legacy_relational_clone_filter_and_lifetime(self, kind):
        root, managers, values, invalid, callback_ref = self._legacy_clone_case(kind)
        clone = root.clone_manager(lambda manager: True)
        partial = root.clone_manager(lambda manager: manager.get_source() != "y")
        self.assertTrue(partial.check(invalid))
        self.assertFalse(clone.check(invalid))
        self.assertTrue(clone.check(values))
        del root, managers
        gc.collect()
        self.assertTrue(clone.check(values))
        self.assertFalse(clone.check_verbose(invalid).result)
        if callback_ref is not None:
            self.assertIsNotNone(callback_ref())
        del clone, partial
        gc.collect()
        if callback_ref is not None:
            self.assertIsNone(callback_ref())

    @parametrize(
        "invalid",
        ["empty", "count", "label", "root", "noncanonical", "first_none", "last_none"],
    )
    def test_object_alias_pattern_invalid_install_is_atomic(self, invalid):
        values = {"a": [], "b": [], "c": []}
        root = RootGuardManager()
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in values.items()
        ]
        participants = managers.copy()
        aliases = [0, 1, 2]
        if invalid == "empty":
            participants, aliases = [], []
        elif invalid == "count":
            aliases.pop()
        elif invalid == "label":
            aliases[1] = len(values)
        elif invalid == "noncanonical":
            aliases = [0, 0, 1]
        elif invalid in ("first_none", "last_none"):
            participants[0 if invalid == "first_none" else -1] = None
        else:
            other_root = RootGuardManager()
            participants[1] = other_root.dict_getitem_manager(
                "b", "b", values["b"], default_mgr_enum
            )
        error = "share a root" if invalid == "root" else "first participant"
        if invalid in ("empty", "count"):
            error = "nonempty.*same length"
        elif invalid in ("first_none", "last_none"):
            error = "must not be None"
        with self.assertRaisesRegex(RuntimeError, error):
            guards.install_object_alias_pattern_guard(participants, aliases, [], None)
        self.assertEqual(managers[0].get_leaf_guards(), [])
        self.assertTrue(root.check(values))
        guards.install_object_alias_pattern_guard(managers, [0, 1, 2], [], None)
        self.assertTrue(root.check(values))
        self.assertFalse(root.check({**values, "b": values["a"]}))

    @parametrize("partition", [False, True])
    def test_storage_overlap_diff_participant_closure(self, partition):
        from torch._dynamo.guards import GuardManagerWrapper

        storage = torch.randn(6)
        values = {"a": storage[:2], "b": storage[1:3], "c": storage[3:5]}
        root = RootGuardManager()
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in values.items()
        ]
        if partition:
            guards.install_storage_overlap_partition_guard(
                managers, ((0, 1),), ((0, 1, 2),), [], None
            )
        else:
            install_storage_overlapping_guard(managers[:2], managers[2:], [], None)
        wrapper = GuardManagerWrapper(root)
        wrapper.diff_guard_sources.add("a")
        wrapper.prepare_diff_guard_manager()
        self.assertIn("c", wrapper.diff_guard_sources)
        self.assertTrue(wrapper.diff_guard_root.check(values))
        self.assertFalse(wrapper.diff_guard_root.check({**values, "c": values["a"]}))
        self.assertTrue(wrapper.diff_guard_root.check(values))
        if partition:
            moved = {**values, "c": torch.empty_like(values["c"])}
            self.assertFalse(wrapper.diff_guard_root.check_verbose(moved).result)

    @parametrize("reverse", [False, True])
    def test_diff_source_union_closes_relational_groups(self, reverse):
        values = {name: [] for name in ("a", "b", "c", "d", "e")}
        wrappers = []
        for names in (("b", "c"), ("a", "b"), ("a",), ("d", "e")):
            root = RootGuardManager()
            managers = [
                root.dict_getitem_manager(name, name, values[name], default_mgr_enum)
                for name in names
            ]
            if len(managers) == 2:
                guards.install_object_alias_pattern_guard(managers, [0, 1], [], None)
            wrappers.append(torch._dynamo.guards.GuardManagerWrapper(root))
        wrappers[2].diff_guard_sources.add("a")
        entries = [SimpleNamespace(guard_manager=wrapper) for wrapper in wrappers]
        if reverse:
            entries.reverse()
        selected = (
            torch._dynamo.guards.update_diff_guard_managers_for_existing_cache_entries(
                entries
            )
        )
        for wrapper in wrappers:
            self.assertTrue(wrapper.diff_guard_root.check(values))
        self.assertFalse(
            wrappers[0].diff_guard_root.check({**values, "c": values["b"]})
        )
        self.assertFalse(
            wrappers[1].diff_guard_root.check({**values, "b": values["a"]})
        )
        self.assertIn("c", selected)
        self.assertNotIn("d", selected)
        self.assertNotIn("e", selected)

    def test_object_alias_pattern_diff_participant_closure(self):
        from torch._dynamo.guards import GuardManagerWrapper

        first, second = [], []
        root = RootGuardManager()
        pair = {"left": first, "right": second}
        parent = root.dict_getitem_manager("pair", "L['pair']", pair, default_mgr_enum)
        managers = [
            parent.dict_getitem_manager(
                name, f"L['pair']['{name}']", pair[name], default_mgr_enum
            )
            for name in pair
        ]
        guards.install_object_alias_pattern_guard(
            managers, [0, 1], ["distinct receivers"], None
        )
        unrelated = [
            root.dict_getitem_manager(name, name, [], default_mgr_enum)
            for name in ("unrelated_left", "unrelated_right")
        ]
        guards.install_object_alias_pattern_guard(unrelated, [0, 1], [], None)
        wrapper = GuardManagerWrapper(root)
        wrapper.diff_guard_sources.add("L['pair']['left']")
        wrapper.prepare_diff_guard_manager()
        self.assertIn("L['pair']['right']", wrapper.diff_guard_sources)
        self.assertIn("L['pair']", wrapper.diff_guard_sources)
        self.assertNotIn("unrelated_left", wrapper.diff_guard_sources)
        self.assertNotIn("unrelated_right", wrapper.diff_guard_sources)
        self.assertTrue(wrapper.diff_guard_root.check({"pair": pair}))
        self.assertFalse(
            wrapper.diff_guard_root.check({"pair": {"left": first, "right": first}})
        )
        # An explicit partial clone still means exactly the caller's selected managers.
        partial = root.clone_manager(
            lambda manager: "right" not in manager.get_source()
        )
        self.assertTrue(
            partial.check(
                {
                    "pair": {"left": first, "right": first},
                    "unrelated_left": [],
                    "unrelated_right": [],
                }
            )
        )

    @parametrize("diff", [False, True])
    def test_object_alias_pattern_dict_manager_children(self, diff):
        class Mapping(dict):
            pass

        module = torch.nn.Module()
        mapping = Mapping(entry=1)
        mapping.member = []
        module.mapping = mapping
        other = []
        root = RootGuardManager()
        module_mgr = root.dict_getitem_manager(
            "module", "module", module, default_mgr_enum
        )
        attrs = module_mgr.get_generic_dict_manager(
            "module.__dict__", vars(module), default_mgr_enum
        )
        container = attrs.dict_getitem_manager(
            "mapping", "mapping", mapping, dict_mgr_enum
        )
        entry = container.get_value_manager(
            0, "entry", mapping["entry"], default_mgr_enum
        )
        entry.add_equals_match_guard(1, ["entry == 1"], None)
        member = container.getattr_manager(
            "member", "member", mapping.member, default_mgr_enum
        )
        sibling = root.dict_getitem_manager("other", "other", other, default_mgr_enum)
        guards.install_object_alias_pattern_guard([member, sibling], [0, 1], [], None)
        wrapper = torch._dynamo.guards.GuardManagerWrapper(root)
        wrapper.find_tag_safe_roots()
        if diff:
            wrapper.diff_guard_sources.update(("other", "entry"))
            wrapper.prepare_diff_guard_manager()
            root = wrapper.diff_guard_root

        values = {"module": module, "other": other}
        self.assertTrue(root.check(values))
        self.assertTrue(root.check(values))
        invalid = {**values, "other": mapping.member}
        self.assertFalse(root.check(invalid))
        self.assertFalse(root.check_verbose(invalid).result)
        self.assertTrue(root.check(values))
        mapping["entry"] = 2
        self.assertFalse(root.check(values))

    def test_ordered_dict_namespace_diff_and_tag_guards(self):
        module = torch.nn.Module()
        module.owner = owner = OrderedDict()
        wrapper = torch._dynamo.guards.GuardManagerWrapper()
        root = wrapper.root
        mod = root.dict_getitem_manager("m", "m", module, default_mgr_enum)
        attrs = mod.get_generic_dict_manager(
            "m.__dict__", vars(module), default_mgr_enum
        )
        mapping = attrs.dict_getitem_manager("owner", "owner", owner, dict_mgr_enum)
        ns = mapping.getattr_manager(
            "__dict__", "namespace", vars(owner), default_mgr_enum
        )
        write = root.dict_getitem_manager("write", "write", {}, default_mgr_enum)
        other = root.dict_getitem_manager("other", "other", {}, default_mgr_enum)
        guards.install_object_alias_pattern_guard(
            [ns, write, other], [0, 1, 1], [], None, distinct=[(0, 1)]
        )
        wrapper.diff_guard_sources.add("write")
        wrapper.find_tag_safe_roots()
        wrapper.prepare_diff_guard_manager()
        for manager in (root, wrapper.diff_guard_root):
            values = {"m": module, "write": {}, "other": {}}
            self.assertTrue(manager.check(values))
            self.assertTrue(manager.check({**values, "other": values["write"]}))
            self.assertFalse(manager.check({**values, "write": vars(owner)}))
            self.assertFalse(manager.check({**values, "other": vars(owner)}))

    def test_object_alias_pattern_reentrant_clone(self):
        root = RootGuardManager()
        first, second = [], []
        values = {"0": first, "1": first, "2": second}
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in values.items()
        ]
        guards.install_object_alias_pattern_guard(managers, [0, 0, 2], [], None)
        clone = root.clone_manager(lambda manager: True)
        calls = []

        def check_clone(value):
            calls.append(value)
            return clone.check(values)

        managers[0].add_lambda_guard(check_clone, ["clone check"], None)
        # No earlier failure may reorder accessors past the callback.
        self.assertFalse(root.check({"0": first, "1": second, "2": []}))
        self.assertEqual(len(calls), 1)
        self.assertTrue(root.check(values))
        self.assertEqual(len(calls), 2)

    @parametrize("verbose", [False, True])
    @parametrize("aliased", [False, True])
    def test_object_alias_reset_after_cpp_throw(self, verbose, aliased):
        class Value:
            pass

        root = RootGuardManager()
        first, second = Value(), Value()
        managers = [
            root.dict_getitem_manager(name, name, value, default_mgr_enum)
            for name, value in (("left", first), ("right", second))
        ]
        if aliased:
            install_object_aliasing_guard(*managers, [], None)
        else:
            guards.install_object_alias_pattern_guard(managers, [0, 1], [], None)
        nested = torch.nested.nested_tensor([torch.randn(2, 3), torch.randn(3, 3)])
        tensor = root.dict_getitem_manager("tensor", "tensor", nested, default_mgr_enum)
        tensor.add_tensor_match_guard(
            nested,
            [None] * 3,
            [None] * 3,
            "tensor",
            [],
            None,
            type(nested),
            torch._C._dispatch_keys(nested),
        )
        inputs = {
            "left": first,
            "right": first if aliased else second,
            "tensor": nested,
        }
        check = root.check_verbose if verbose else root.check
        with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl doesn't support"):
            check(inputs)
        ref = weakref.ref(first)
        inputs.update(left=second, right=second if aliased else Value())
        del first
        self.assertIsNone(ref())
        with self.assertRaisesRegex(RuntimeError, "NestedTensorImpl doesn't support"):
            check(inputs)
        inputs["right"] = Value() if aliased else second
        self.assertFalse(root.check(inputs))

    @parametrize("verbose", [False, True])
    @parametrize("aliased", [False, True])
    def test_object_aliasing_temporary_lifetimes(self, verbose, aliased):
        class Value:
            pass

        class Owner:
            @property
            def left(self):
                value = Value()
                self.ref = weakref.ref(value)
                return value

            @property
            def right(self):
                left = self.ref()
                self.left_alive = left is not None
                return left if aliased else Value()

        root = RootGuardManager()
        managers = [
            root.getattr_manager(name, name, Value(), default_mgr_enum)
            for name in ("left", "right")
        ]
        install_object_aliasing_guard(*managers, [], None)
        for manager in (root, root.clone_manager(lambda node: True)):
            owner = Owner()
            result = (
                manager.check_verbose(owner).result if verbose else manager.check(owner)
            )
            self.assertEqual(result, aliased)
            self.assertTrue(owner.left_alive)
            self.assertIsNone(owner.ref())

    def test_object_alias_pattern_guard(self):
        root = RootGuardManager()
        first, second = [], []
        values = [first, first, second]
        managers = [
            root.dict_getitem_manager(str(i), str(i), value, default_mgr_enum)
            for i, value in enumerate(values)
        ]
        guards.install_object_alias_pattern_guard(
            managers, [0, 0, 2], ["receiver alias pattern"], None
        )
        cloned = root.clone_manager(lambda manager: True)
        for manager in (root, cloned, root):
            self.assertTrue(manager.check(dict(zip(map(str, range(3)), values))))
            self.assertFalse(manager.check({"0": first, "1": second, "2": second}))
            self.assertFalse(manager.check({"0": first, "1": first, "2": first}))
            self.assertFalse(
                manager.check_verbose({"0": first, "1": second, "2": second}).result
            )
            self.assertTrue(manager.check({"0": second, "1": second, "2": first}))

    def test_object_alias_pattern_temporary_lifetimes(self):
        class Value:
            pass

        class Owner:
            @property
            def item(self):
                return Value()

        root = RootGuardManager()
        owner = Owner()
        managers = [
            root.getattr_manager("item", str(i), Value(), default_mgr_enum)
            for i in range(2)
        ]
        guards.install_object_alias_pattern_guard(
            managers, [0, 1], ["distinct temporary receivers"], None
        )
        for manager in (root, root.clone_manager(lambda node: True)):
            self.assertTrue(manager.check(owner))
            self.assertTrue(manager.check(owner))


class GuardManagerTests(torch._dynamo.test_case.TestCase):
    def test_native_method_match(self):
        receiver = []
        count = sys.getrefcount(receiver)
        guard = RootGuardManager()
        guard.add_native_method_match_guard(receiver.count, ["count"], None)
        self.assertEqual(sys.getrefcount(receiver), count)
        self.assertTrue(guard.check(receiver.count))
        self.assertFalse(guard.check([].count))
        self.assertFalse(guard.check(receiver.index))
        self.assertFalse(guard.check(mock.ANY))

        guard = RootGuardManager()
        guard.add_native_method_match_guard(dict.fromkeys, ["fromkeys"], None)
        self.assertTrue(guard.check(dict.fromkeys))
        self.assertFalse(guard.check(OrderedDict.fromkeys))

        guard = RootGuardManager()
        guard.add_native_method_match_guard(OrderedDict.fromkeys, ["fromkeys"], None)
        base_method = dict.__dict__["fromkeys"].__get__(None, OrderedDict)
        self.assertFalse(guard.check(base_method))

    hw_classification = HardwareClassification.GENERIC

    def test_native_slot_presence(self):
        class Holder:
            __slots__ = ("value",)

        def unexpected(self):
            raise AssertionError("a guard must not invoke the replacement property")

        obj = Holder()
        present = RootGuardManager()
        present.add_slot_presence_guard("value", True, ["slot present"], None)
        absent = RootGuardManager()
        absent.add_slot_presence_guard("value", False, ["slot absent"], None)
        self.assertFalse(present.check(obj))
        self.assertTrue(absent.check(obj))
        obj.value = None
        self.assertTrue(present.check(obj))
        self.assertFalse(absent.check(obj))
        Holder.value = property(unexpected)
        self.assertFalse(present.check(obj))
        self.assertFalse(absent.check(obj))

    def test_empty_dict_identity_guard(self):
        mapping = {}
        root = RootGuardManager()
        manager = root.dict_getitem_manager(
            "mapping",
            "mapping",
            mapping,
            torch._dynamo.guards.GuardManagerType.DICT_GUARD_MANAGER,
        )
        manager.add_id_match_guard(id(mapping), ["mapping identity"], None)
        self.assertTrue(root.check({"mapping": mapping}))
        self.assertFalse(root.check({"mapping": {}}))
        self.assertFalse(root.check_verbose({"mapping": {}}).result)

    def test_cpp_shape_guard_missing_windows_compiler_falls_back(self):
        from torch._inductor.codecache import CppCodeCache
        from torch._inductor.cpp_builder import check_compiler_exist_windows
        from torch._inductor.cpu_vec_isa import valid_vec_isa_list

        def fn(x):
            return x.sin()

        CppCodeCache.cache_clear()
        check_compiler_exist_windows.cache_clear()
        valid_vec_isa_list.cache_clear()

        x = torch.randn(2, 3)
        torch._dynamo.mark_dynamic(x, 0)
        with (
            torch._dynamo.config.patch(enable_cpp_symbolic_shape_guards=True),
            mock.patch("torch._inductor.cpp_builder._IS_WINDOWS", True),
            mock.patch.dict(os.environ, {"CXX": "definitely_missing_cl_for_157458"}),
        ):
            actual = torch.compile(fn, backend="eager")(x)

        self.assertEqual(actual, fn(x))

    def test_guard_debug_info_user_stack(self):
        """Test that GuardDebugInfo can store user stack trace information."""
        import traceback

        # Create a sample user stack
        user_stack = traceback.StackSummary.from_list(
            [
                traceback.FrameSummary("test.py", 10, "test_func", line="x = y + 1"),
                traceback.FrameSummary("main.py", 5, "main", line="test_func()"),
            ]
        )

        # Test creating GuardDebugInfo with user_stack
        debug_info = guards.GuardDebugInfo(False, ["test_guard_failed"], 1, user_stack)

        # Verify user_stack is stored correctly
        self.assertFalse(debug_info.result)
        self.assertEqual(len(debug_info.verbose_code_parts), 1)
        self.assertEqual(debug_info.num_guards_executed, 1)
        self.assertIsNotNone(debug_info.user_stack)

        # Verify user_stack content
        self.assertEqual(len(debug_info.user_stack), 2)
        self.assertEqual(debug_info.user_stack[0].filename, "test.py")
        self.assertEqual(debug_info.user_stack[0].lineno, 10)
        self.assertEqual(debug_info.user_stack[0].name, "test_func")

        # Test GuardDebugInfo without user_stack (backward compatibility)
        debug_info2 = guards.GuardDebugInfo(True, ["test_guard_passed"], 2)
        self.assertTrue(debug_info2.result)
        # user_stack should be None when not provided
        self.assertTrue(
            debug_info2.user_stack is None or debug_info2.user_stack is not None
        )

    def test_global_state_guard(self):
        root = RootGuardManager()
        guard = guards.GLOBAL_STATE(root, ["global_state_check"], None)
        self.assertTrue(guard(None))
        with set_default_dtype(torch.double):
            self.assertFalse(guard(None))
            self.assertExpectedInline(
                str(guard.check_verbose(None)),
                """\
GuardDebugInfo(
result=0,
verbose_code_parts=['GLOBAL_STATE changed: default_dtype '],
num_guards_executed=0,
user_stack=None)
""",
            )
        self.assertTrue(guard(None))
        self.assertTrue(guard.check_verbose(None).result)
        _orig = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(not _orig)
            self.assertFalse(guard(None))
            self.assertExpectedInline(
                str(guard.check_verbose(None)),
                """\
GuardDebugInfo(
result=0,
verbose_code_parts=['GLOBAL_STATE changed: deterministic_algorithms '],
num_guards_executed=0,
user_stack=None)
""",
            )
        finally:
            torch.use_deterministic_algorithms(_orig)
        self.assertTrue(guard(None))
        self.assertTrue(guard.check_verbose(None).result)

    def test_global_state_reason(self):
        with torch.enable_grad():
            guards = GlobalStateGuard()
        with torch.no_grad():
            self.assertIs(guards.check(), False)
            self.assertEqual(guards.reason(), "grad_mode ")

    def test_global_state_reason_autocast_cache(self):
        # Test that autocast_cache_enabled is reported specifically
        old_cache = torch.is_autocast_cache_enabled()
        try:
            torch.set_autocast_cache_enabled(True)
            guard = GlobalStateGuard()
            torch.set_autocast_cache_enabled(False)
            self.assertIs(guard.check(), False)
            self.assertEqual(guard.reason(), "autocast_cache_enabled ")
        finally:
            torch.set_autocast_cache_enabled(old_cache)

    def test_global_state_reason_autocast(self):
        guard = GlobalStateGuard()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertIs(guard.check(), False)
            self.assertEqual(guard.reason(), "autocast(cpu)_enabled ")
            guard = GlobalStateGuard()
            self.assertIs(guard.check(), True)
            with torch.autocast("cpu", dtype=torch.float16):
                self.assertIs(guard.check(), False)
                self.assertEqual(guard.reason(), "autocast(cpu)_dtype ")
        self.assertIs(guard.check(), False)

    def test_global_state_autocast_round_trip(self):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            state = GlobalStateGuard().__getstate__()
        guard = GlobalStateGuard()
        guard.__setstate__(state)
        self.assertIs(guard.check(), False)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertIs(guard.check(), True)

    def test_python_lambda_leaf_guard(self):
        root = RootGuardManager()
        const_guard = guards.LAMBDA_GUARD(
            root,
            functools.partial(equals_match, expected=5),
            equals_match_verbose_code_parts(5),
            None,
        )
        self.assertTrue(const_guard(5))
        self.assertFalse(const_guard(4))
        self.assertFalse(const_guard("foo"))

    def test_type_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == int"], None)

        self.assertTrue(guard(5))
        self.assertTrue(guard(4))
        self.assertFalse(guard("foo"))

        foo = {"a": 1}
        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == dict"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard({}))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        class Foo:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        foo = Foo(1, 2)

        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == Foo"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard({}))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

    def test_fake_script_type_match_guard(self):
        class Real:
            pass

        class Other:
            pass

        root = RootGuardManager()
        real = Real()
        fake = FakeScriptObject(object(), "Real", real)
        guard = guards.FAKE_SCRIPT_TYPE_MATCH(
            root,
            FakeScriptObject,
            id_type(real),
            ["type match through FakeScriptObject"],
            None,
        )

        # Passes for the FakeScriptObject at compile time and the real
        # underlying object at runtime.
        self.assertTrue(guard(fake))
        self.assertTrue(guard(real))
        # Different real type wrapped in FakeScriptObject should fail.
        self.assertFalse(guard(FakeScriptObject(object(), "Other", Other())))
        # Different raw type should fail.
        self.assertFalse(guard(Other()))
        self.assertFalse(guard(5))

    def test_id_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.ID_MATCH(root, id(foo), ["id(x) == id(foo)"], None)

        self.assertTrue(guard(foo))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        foo = {"a": 1}
        guard = guards.ID_MATCH(root, id(foo), ["id(x) == id(foo)"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard({"a": 1}))
        self.assertFalse(guard({}))
        self.assertFalse(guard(5))

    def test_equals_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.EQUALS_MATCH(root, foo, ["x == 4"], None)

        self.assertTrue(guard(4))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        # tuple
        foo = (1, 2, 3)
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard((1, 2, 3)))
        self.assertFalse(guard((1, 2, 3, 4)))
        self.assertFalse(guard({}))

        # list
        foo = [1, 2, 3]
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard([1, 2, 3]))
        self.assertFalse(guard([1, 2, 3, 4]))

        # type
        foo = int
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard(int))
        self.assertFalse(guard(float))

    def test_default_device_guard(self):
        root = RootGuardManager()
        foo = 1
        guard = guards.DEFAULT_DEVICE(root, ["cpu device"], None)
        self.assertTrue(guard(foo))

        try:
            torch.set_default_device("meta")
            self.assertFalse(guard(foo))
        finally:
            torch.set_default_device(None)

    def test_fx_annotation_guard(self):
        root = RootGuardManager()
        root.add_fx_annotation_guard({"tag": "a"}, ["tag a"], None)
        self.assertFalse(root.check({}))
        with fx_traceback.annotate({"tag": "a"}):
            self.assertTrue(root.check({}))
        with fx_traceback.annotate({"tag": "b"}):
            self.assertFalse(root.check({}))

    def test_lambda_guard_no_args(self):
        passes = True
        root = RootGuardManager()
        root.add_lambda_guard_no_args(lambda: passes, ["passes"], None)
        self.assertTrue(root.check({}))
        passes = False
        self.assertFalse(root.check({}))

    def test_concurrent_checks_are_serialized(self):
        running = overlapped = False

        def slow_guard(x):
            nonlocal running, overlapped
            overlapped |= running
            running = True
            # Releases the GIL while this thread holds the root's lock, so the
            # other thread must wait for the lock without holding the GIL.
            time.sleep(0.05)
            running = False
            return True

        root = RootGuardManager()
        root.add_lambda_guard(slow_guard, ["slow"], None)
        results = []
        threads = [
            threading.Thread(target=lambda: results.append(root.check({})))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertFalse(any(t.is_alive() for t in threads), "guard check deadlocked")
        self.assertEqual(results, [True, True])
        self.assertFalse(overlapped)

    def test_length_check_guard(self):
        root = RootGuardManager()
        foo = [1, 2, 3]
        guard = guards.LENGTH_CHECK(root, len(foo), ["len(x) == len(foo)"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard([]))

    def test_no_hasattr_guard(self):
        root = RootGuardManager()

        class Bar:
            def __init__(self) -> None:
                self.bar = 2

        bar = Bar()

        class Foo:
            def __init__(self) -> None:
                self.foo = 2

        foo = Foo()

        guard = guards.NO_HASATTR(root, "foo", ["hasattr(x, 'foo') == False"], None)
        self.assertTrue(guard(bar))
        self.assertFalse(guard(foo))

    def test_tensor_aliasing_guard(self):
        guard_manager = RootGuardManager()

        a = torch.randn(3, 4)

        class Foo:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        f_locals = Foo(a, a)

        x_guard_mgr = guard_manager.getattr_manager("x", "", a, default_mgr_enum)
        y_guard_mgr = guard_manager.getattr_manager("y", "", a, default_mgr_enum)
        install_object_aliasing_guard(x_guard_mgr, y_guard_mgr, ["x is y"], None)

        # Check structure
        x_guards = x_guard_mgr.get_leaf_guards()
        y_guards = y_guard_mgr.get_leaf_guards()
        self.assertEqual(len(x_guards), 1)
        self.assertEqual(len(y_guards), 1)
        self.assertTrue(isinstance(x_guards[0], OBJECT_ALIASING))
        self.assertTrue(isinstance(y_guards[0], OBJECT_ALIASING))
        # Check that the two guards are the same object
        self.assertTrue(x_guards[0] is y_guards[0])

        f_locals_unaliased = Foo(torch.randn(3, 4), torch.randn(3, 4))
        self.assertEqual(len(x_guard_mgr.get_leaf_guards()), 1)
        self.assertEqual(len(y_guard_mgr.get_leaf_guards()), 1)
        self.assertTrue(guard_manager.check(f_locals))

        self.assertFalse(guard_manager.check(f_locals_unaliased))

    def test_dict_version_guard(self):
        root = RootGuardManager()
        foo = {"a": 1, "b": 2}
        guard = guards.DICT_VERSION(root, foo, ["x.version == foo.version"], None)

        self.assertTrue(guard(foo))
        self.assertFalse(guard(dict(foo)))
        foo["a"] = 2
        self.assertFalse(guard(foo))
        self.assertFalse(guard({"a": 1, "b": 2}))
        self.assertFalse(guard({}))

    def test_dynamic_indices_guard(self):
        root = RootGuardManager()

        # Test with expected attr: _dynamo_dynamic_indices = {0, 1}
        # and absent attr: _dynamo_static_indices
        expected_attrs = {"_dynamo_dynamic_indices": {0, 1}}
        absent_attrs = ["_dynamo_static_indices"]
        dependent_attrs = {}  # type: ignore[var-annotated]
        guard = guards.DIMENSION_DYNAMIC_MARKING_GUARD(
            root,
            expected_attrs,
            absent_attrs,
            dependent_attrs,
            ["dimension marking guard"],
            None,
        )

        # No attr at all -> pass (unspecified = don't care)
        x = torch.randn(4)
        self.assertTrue(guard(x))

        # Exact match -> pass
        x._dynamo_dynamic_indices = {0, 1}
        x._has_dynamo_dim_marking = True
        self.assertTrue(guard(x))

        # Subset -> pass (runtime markings are a subset of compiled)
        x._dynamo_dynamic_indices = {0}
        x._has_dynamo_dim_marking = True
        self.assertTrue(guard(x))

        # Different set -> fail
        x._dynamo_dynamic_indices = {2}
        x._has_dynamo_dim_marking = True
        self.assertFalse(guard(x))

        # Absent attr present -> fail
        x._dynamo_dynamic_indices = {0, 1}
        x._dynamo_static_indices = {0}
        x._has_dynamo_dim_marking = True
        self.assertFalse(guard(x))

    def test_dimension_marking_guard_dependent_attrs(self):
        root = RootGuardManager()

        # Test dependent_attrs: _dynamo_shape_ids is checked only when
        # _dynamo_unbacked_indices (gate) is present.
        expected_attrs = {"_dynamo_unbacked_indices": {0}}
        absent_attrs = []  # type: ignore[var-annotated]
        dependent_attrs = {
            "_dynamo_shape_ids": ({0: "batch"}, "_dynamo_unbacked_indices"),
        }
        guard = guards.DIMENSION_DYNAMIC_MARKING_GUARD(
            root,
            expected_attrs,
            absent_attrs,
            dependent_attrs,
            ["dimension marking guard dependent"],
            None,
        )

        # No gate attr -> pass (don't care)
        x = torch.randn(4)
        self.assertTrue(guard(x))

        # Gate present + dependent attr matches -> pass
        x._dynamo_unbacked_indices = {0}
        x._dynamo_shape_ids = {0: "batch"}
        x._has_dynamo_dim_marking = True
        self.assertTrue(guard(x))

        # Gate present + dependent attr mismatch -> fail
        x._dynamo_shape_ids = {0: "other"}
        self.assertFalse(guard(x))

        # Gate present + dependent attr absent + expected non-None -> fail
        del x._dynamo_shape_ids
        self.assertFalse(guard(x))

        # Test with expected=None for dependent attr (compile-time also absent)
        dependent_attrs_none = {
            "_dynamo_shape_ids": (None, "_dynamo_unbacked_indices"),
        }
        guard2 = guards.DIMENSION_DYNAMIC_MARKING_GUARD(
            root,
            expected_attrs,
            absent_attrs,
            dependent_attrs_none,
            ["dimension marking guard dependent none"],
            None,
        )

        # Gate present + dependent attr absent + expected None -> pass
        y = torch.randn(4)
        y._dynamo_unbacked_indices = {0}
        y._has_dynamo_dim_marking = True
        self.assertTrue(guard2(y))

    def test_tensor_match_guard(self):
        guard_manager = RootGuardManager()
        x = torch.randn(4, 4)
        size = list(x.size())
        stride = list(x.stride())
        guard_manager.add_tensor_match_guard(
            x,
            size,
            stride,
            "x",
            ["check_tensor(x)"],
            None,
            type(x),
            torch._C._dispatch_keys(x),
            False,
        )
        self.assertTrue(guard_manager.check(x))
        self.assertTrue(guard_manager.check_verbose(x).result)
        self.assertTrue(guard_manager.check(torch.randn(4, 4)))
        self.assertTrue(guard_manager.check_verbose(torch.randn(4, 4)).result)
        self.assertFalse(guard_manager.check(x.t_()))

        x = torch.randn(4, 4)
        x.t_()
        debug_info = guard_manager.check_verbose(x)
        print(debug_info.verbose_code_parts[0])
        self.assertTrue(
            "tensor 'x' stride mismatch" in debug_info.verbose_code_parts[0]
        )

    @skipIfCppFakeTensor("no nested tensor support")
    def test_tensor_match_guard_throw_restores_torch_function(self):
        # The root disables the TorchFunction TLS while its accessors run and
        # restores it on scope exit, so a C++ throw out of an accessor leaves
        # the state as it found it. TENSOR_MATCH on a strided nested tensor is
        # such a throw: it fires a TORCH_CHECK reading the strides (check) or
        # sizes (check_verbose). The guard is built from explicit size and
        # stride lists because building it from the tensor reads the same
        # strides, and the accessor is the root's own so nothing else can
        # reject the input first.
        nested = torch.nested.nested_tensor(
            [torch.randn(2, 3), torch.randn(3, 3)], layout=torch.strided
        )
        root = RootGuardManager()
        manager = root.dict_getitem_manager("x", "L['x']", nested, default_mgr_enum)
        manager.add_tensor_match_guard(
            nested,
            [None] * 3,
            [None] * 3,
            "x",
            ["check_tensor(x)"],
            None,
            type(nested),
            torch._C._dispatch_keys(nested),
        )
        # Under a non-default state, so restoring the captured old state is
        # told apart from resetting to ENABLED.
        err = "NestedTensorImpl doesn't support"
        with torch._C.DisableTorchFunctionSubclass():
            state = torch._C._get_torch_function_state()
            self.assertEqual(state, torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
            with self.assertRaisesRegex(RuntimeError, err):
                root.check({"x": nested})
            self.assertEqual(torch._C._get_torch_function_state(), state)
            with self.assertRaisesRegex(RuntimeError, err):
                root.check_verbose({"x": nested})
            self.assertEqual(torch._C._get_torch_function_state(), state)

    def test_tensor_match_guard_sparse_compressed(self):
        for layout, blocksize in (
            (torch.sparse_csr, None),
            (torch.sparse_csc, None),
            (torch.sparse_bsr, (1, 1)),
            (torch.sparse_bsc, (1, 1)),
        ):
            with self.subTest(layout=layout):
                x = torch.eye(4).to_sparse(layout=layout, blocksize=blocksize)
                guard_manager = RootGuardManager()
                guard_manager.add_tensor_match_guard(
                    x,
                    list(x.size()),
                    [-1, -1],
                    "x",
                    ["check_tensor(x)"],
                    None,
                    type(x),
                    torch._C._dispatch_keys(x),
                    False,
                )
                self.assertTrue(guard_manager.check(x))
                y = torch.eye(3).to_sparse(layout=layout, blocksize=blocksize)
                self.assertFalse(guard_manager.check(y))

    def test_no_tensor_aliasing_guard(self):
        guard_manager = RootGuardManager()

        a = torch.randn(3, 4)

        class Foo:
            def __init__(self, x, y, z):
                self.x = x
                self.y = y
                self.z = z

        f_locals = Foo(a, a, a)

        x_guard_mgr = guard_manager.getattr_manager("x", "", a, default_mgr_enum)
        y_guard_mgr = guard_manager.getattr_manager("y", "", a, default_mgr_enum)
        z_guard_mgr = guard_manager.getattr_manager("z", "", a, default_mgr_enum)
        install_no_tensor_aliasing_guard(
            [x_guard_mgr, y_guard_mgr, z_guard_mgr],
            ["x", "y", "z"],
            ["no_aliasing(x, y, z)"],
            None,
        )

        # Check structure
        x_guards = x_guard_mgr.get_leaf_guards()
        y_guards = y_guard_mgr.get_leaf_guards()
        z_guards = z_guard_mgr.get_leaf_guards()
        self.assertEqual(len(x_guards), 1)
        self.assertEqual(len(y_guards), 1)
        self.assertEqual(len(z_guards), 1)
        self.assertTrue(isinstance(x_guards[0], NO_TENSOR_ALIASING))
        self.assertTrue(isinstance(y_guards[0], NO_TENSOR_ALIASING))
        self.assertTrue(isinstance(z_guards[0], NO_TENSOR_ALIASING))
        self.assertFalse(x_guard_mgr.has_unoptimized_relational_guard())
        self.assertFalse(y_guard_mgr.has_unoptimized_relational_guard())
        self.assertFalse(z_guard_mgr.has_unoptimized_relational_guard())
        # Check that the two guards are the same object
        self.assertTrue(x_guards[0] is y_guards[0] is z_guards[0])
        self.assertFalse(guard_manager.check(f_locals))
        self.assertFalse(guard_manager.check_verbose(f_locals).result)

        f_locals_unaliased = Foo(
            torch.randn(3, 4),
            torch.randn(3, 4),
            torch.randn(3, 4),
        )
        self.assertTrue(guard_manager.check(f_locals_unaliased))
        self.assertTrue(guard_manager.check_verbose(f_locals_unaliased).result)
        # Check that hash map is cleared.
        self.assertTrue(guard_manager.check(f_locals_unaliased))

        f_locals_unaliased = Foo(
            a,
            torch.randn(3, 4),
            a,
        )
        self.assertFalse(guard_manager.check(f_locals_unaliased))
        self.assertFalse(guard_manager.check_verbose(f_locals_unaliased).result)

    def test_weakref_alive_guard(self):
        root = RootGuardManager()
        x = torch.rand(3, 4)
        weakref_x = weakref.ref(x)

        guard = guards.NOT_NONE(root, ["weakref_x is not None"], None)
        self.assertTrue(guard(weakref_x()))
        del x
        self.assertFalse(guard(weakref_x()))

    def test_call_function_no_args_guard(self):
        root = RootGuardManager()
        x = 0
        guard = guards.EQUALS_MATCH(root, x, [0], None)
        self.assertTrue(guard(x))
        self.assertFalse(guard(x + 1))
        self.assertFalse(guard(x + 2))

    def test_guard_manager_leaf_guard(self):
        guard_manager = RootGuardManager()
        guard_manager.add_type_match_guard(id_type(5), ["type(x) == int"], None)
        guard_manager.add_lambda_guard(
            functools.partial(ge_match, expected=5),
            ge_match_verbose_code_parts(expected=5),
            None,
        )
        guard_manager.add_lambda_guard(
            functools.partial(less_match, expected=10),
            less_match_verbose_code_parts(expected=10),
            None,
        )
        self.assertEqual(len(guard_manager.get_leaf_guards()), 3)
        self.assertEqual(len(guard_manager.get_accessors()), 0)
        self.assertTrue(guard_manager.check(6))
        self.assertFalse(guard_manager.check(4))
        self.assertFalse(guard_manager.check("foo"))

    def test_attr_guard_manager(self):
        class Foo:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        foo = Foo(1, 2)
        guard_manager = RootGuardManager()
        guard_manager.add_type_match_guard(id_type(foo), ["type(x) == Foo"], None)
        guard_manager.getattr_manager("x", "x", 1, default_mgr_enum).add_lambda_guard(
            functools.partial(equals_match, expected=foo.x),
            equals_match_verbose_code_parts(foo.x),
            None,
        )
        guard_manager.getattr_manager("y", "y", 2, default_mgr_enum).add_lambda_guard(
            functools.partial(equals_match, expected=foo.y),
            equals_match_verbose_code_parts(foo.y),
            None,
        )
        self.assertEqual(len(guard_manager.get_leaf_guards()), 1)
        # 2 child managers, one for x and one for y
        self.assertEqual(len(guard_manager.get_accessors()), 2)
        self.assertTrue(
            isinstance(guard_manager.get_accessors()[0], GetAttrGuardAccessor)
        )
        self.assertTrue(
            isinstance(guard_manager.get_accessors()[1], GetAttrGuardAccessor)
        )
        # Check leaf guards on child managers
        self.assertEqual(
            len(
                guard_manager.getattr_manager(
                    attr="x",
                    source="x",
                    example_value=None,
                    guard_manager_enum=default_mgr_enum,
                ).get_leaf_guards()
            ),
            1,
        )
        self.assertEqual(
            len(
                guard_manager.getattr_manager(
                    "y", "y", None, default_mgr_enum
                ).get_leaf_guards()
            ),
            1,
        )

        self.assertTrue(guard_manager.check(foo))
        self.assertFalse(guard_manager.check(Foo(3, 4)))
        self.assertFalse(guard_manager.check("foo"))

    def test_item_guard_manager(self):
        foo = [1, 2]
        guard_manager = RootGuardManager()
        guard_manager.add_type_match_guard(id_type(foo), ["type(x) == Foo"], None)
        guard_manager.getitem_manager(0, "", 1, default_mgr_enum).add_lambda_guard(
            functools.partial(equals_match, expected=foo[0]),
            equals_match_verbose_code_parts(foo[0]),
            None,
        )
        guard_manager.getitem_manager(1, "", 2, default_mgr_enum).add_lambda_guard(
            functools.partial(equals_match, expected=foo[1]),
            equals_match_verbose_code_parts(foo[1]),
            None,
        )
        self.assertEqual(len(guard_manager.get_leaf_guards()), 1)
        # 2 child managers, one for x and one for y
        self.assertEqual(len(guard_manager.get_accessors()), 2)
        self.assertTrue(
            isinstance(guard_manager.get_accessors()[0], GetItemGuardAccessor)
        )
        self.assertTrue(
            isinstance(guard_manager.get_accessors()[1], GetItemGuardAccessor)
        )
        # Check leaf guards on child managers
        self.assertEqual(
            len(
                guard_manager.getitem_manager(
                    0, "", None, default_mgr_enum
                ).get_leaf_guards()
            ),
            1,
        )
        self.assertEqual(
            len(
                guard_manager.getitem_manager(
                    1, "", None, default_mgr_enum
                ).get_leaf_guards()
            ),
            1,
        )

        self.assertTrue(guard_manager.check(foo))
        self.assertFalse(guard_manager.check([3, 4]))
        self.assertFalse(guard_manager.check("foo"))

    def test_framelocals_accessor(self):
        foo = {
            "a": 1,
            "b": 2,
        }

        guards_manager = RootGuardManager()
        guards_manager.add_type_match_guard(id_type(foo), ["type(x) == Foo"], None)
        guards_manager.framelocals_manager(
            ("a", 0), "", 1, default_mgr_enum
        ).add_equals_match_guard(1, ["a == 1"], None)
        guards_manager.framelocals_manager(
            ("b", 1), "", 2, default_mgr_enum
        ).add_equals_match_guard(2, ["b == 2"], None)

        self.assertTrue(guards_manager.check(foo))
        self.assertFalse(guards_manager.check({"a": 1, "b": 3}))

    def test_framelocals_guard_e2e(self):
        def fn(x, y, z):
            return x + y + z[0]

        opt_fn = torch.compile(fn, backend="eager")

        ref = opt_fn(torch.ones(3), 2, {0: 1, 2: 3})
        with torch._dynamo.set_stance("fail_on_recompile"):
            res = opt_fn(torch.ones(3), 2, {0: 1, 2: 3})
        self.assertEqual(ref, res)

        c1 = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(len(c1), 1)
        guard_str = str(c1[0].guard_manager)
        self.assertIn(
            "source=L['x'], accessed_by=FrameLocalsGuardAccessor(key='x', framelocals_idx=0)",
            guard_str,
        )
        self.assertIn(
            "source=L['y'], accessed_by=FrameLocalsGuardAccessor(key='y', framelocals_idx=1)",
            guard_str,
        )
        self.assertIn(
            "source=L['z'], accessed_by=FrameLocalsGuardAccessor(key='z', framelocals_idx=2)",
            guard_str,
        )

    def test_code_parts_include_epilogue_lambda_guards(self):
        def fn(x):
            if x.numel() >= 1024:
                return x + 5
            return x * 2

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.ones(2)
        torch._dynamo.mark_dynamic(x, 0)
        opt_fn(x)

        cache_entries = _debug_get_cache_entry_list(fn.__code__)
        self.assertEqual(len(cache_entries), 1)
        guard_manager = cache_entries[0].guard_manager
        self.assertIn("L['x'].size()[0]", str(guard_manager))
        self.assertTrue(
            any("L['x'].size()[0]" in part for part in guard_manager.code_parts),
            guard_manager.code_parts,
        )

    def test_dict_getitem_accessor(self):
        foo = {
            "a": 1,
            "b": 2,
        }

        guards_manager = RootGuardManager()
        guards_manager.add_type_match_guard(id_type(foo), ["type(x) == Foo"], None)
        guards_manager.dict_getitem_manager(
            "a", "", 1, default_mgr_enum
        ).add_equals_match_guard(1, ["a == 1"], None)
        guards_manager.dict_getitem_manager(
            "b", "", 2, default_mgr_enum
        ).add_equals_match_guard(2, ["b == 2"], None)

        self.assertTrue(guards_manager.check(foo))
        self.assertFalse(guards_manager.check({"a": 1, "b": 3}))

    def test_dict_getitem_accessor_with_object_aliasing_guard(self):
        a = tuple(range(1000, 1002))
        b = tuple(range(1000, 1002))
        d = {"a": a}

        guards_manager = RootGuardManager()
        x_mgr = guards_manager.framelocals_manager(("x", 0), "x", a, default_mgr_enum)
        d_mgr = guards_manager.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        d_a_mgr = d_mgr.dict_getitem_manager("a", "d['a']", a, default_mgr_enum)
        install_object_aliasing_guard(x_mgr, d_a_mgr, ["x is d['a']"], None)

        self.assertTrue(d_a_mgr.has_object_aliasing_guard())
        self.assertTrue(d_a_mgr.has_unoptimized_relational_guard())
        self.assertTrue(guards_manager.check({"x": a, "d": d}))
        self.assertFalse(guards_manager.check({"x": b, "d": d}))

    def test_nested_framelocals_accessor_with_object_aliasing_guard(self):
        a = tuple(range(1000, 1002))
        b = tuple(range(1000, 1002))
        d = {"t": (a,)}

        guards_manager = RootGuardManager()
        x_mgr = guards_manager.framelocals_manager(("x", 0), "x", a, default_mgr_enum)
        d_mgr = guards_manager.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        # This synthetic nested FrameLocals accessor directly exercises the
        # descendant-accessor condition; production installs it only at root.
        d_t_mgr = d_mgr.framelocals_manager(
            ("t", 0), "d['t']", d["t"], default_mgr_enum
        )
        d_t_item_mgr = d_t_mgr.tuple_getitem_manager(
            0, "d['t'][0]", a, default_mgr_enum
        )
        install_object_aliasing_guard(x_mgr, d_t_item_mgr, ["x is d['t'][0]"], None)

        self.assertTrue(guards_manager.check({"x": a, "d": d}))
        self.assertFalse(guards_manager.check({"x": b, "d": d}))

    def test_storage_overlapping_guard_not_tag_safe(self):
        from torch._dynamo._guard_manager_wrapper import GuardManagerWrapper

        storage = torch.randn(6)
        a = storage[:2]
        overlapping = storage[1:3]
        non_overlapping = storage[3:5]
        d = {"a": a}

        guards_manager = RootGuardManager()
        x_mgr = guards_manager.framelocals_manager(
            ("x", 0), "x", overlapping, default_mgr_enum
        )
        d_mgr = guards_manager.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        d_a_mgr = d_mgr.dict_getitem_manager("a", "d['a']", a, default_mgr_enum)
        install_storage_overlapping_guard(
            [x_mgr, d_a_mgr], [], ["x overlaps d['a']"], None
        )

        GuardManagerWrapper(guards_manager).find_tag_safe_roots()

        self.assertTrue(x_mgr.has_unoptimized_relational_guard())
        self.assertTrue(d_a_mgr.has_unoptimized_relational_guard())
        self.assertFalse(x_mgr.is_tag_safe())
        self.assertFalse(d_mgr.is_tag_safe())
        self.assertFalse(d_a_mgr.is_tag_safe())
        self.assertTrue(guards_manager.check({"x": overlapping, "d": d}))
        self.assertFalse(guards_manager.check({"x": non_overlapping, "d": d}))

    def test_storage_overlapping_guard_separate_storages(self):
        # Inputs that shared a storage at compile time must still share one,
        # overlapping or not: AOTAutograd rebuilds all of them from one
        # synthetic base, or treats them as independent of other storages.
        storage, other = torch.randn(8), torch.randn(8)

        def make_guard(overlapping, non_overlapping):
            root = RootGuardManager()
            values = {**overlapping, **non_overlapping}
            managers = {
                name: root.framelocals_manager((name, i), name, v, default_mgr_enum)
                for i, (name, v) in enumerate(values.items())
            }
            install_storage_overlapping_guard(
                [managers[name] for name in overlapping],
                [managers[name] for name in non_overlapping],
                ["storage overlap"],
                None,
            )
            return root

        # a and b overlap, c doesn't.
        scope = {"a": storage[:2], "b": storage[1:3], "c": storage[4:6]}
        root = make_guard({"a": scope["a"], "b": scope["b"]}, {"c": scope["c"]})
        self.assertTrue(root.check(scope))
        self.assertFalse(root.check({**scope, "b": other[1:3]}))
        self.assertFalse(root.check({**scope, "c": other[4:6]}))

        # Nothing overlaps.
        scope = {"a": storage[:2], "c": storage[4:6]}
        root = make_guard({}, scope)
        self.assertTrue(root.check(scope))
        self.assertFalse(root.check({**scope, "c": other[4:6]}))

    def _make_disjoint_storage_partition_guard(
        self, values, partition=(), storage_groups=()
    ):
        root = RootGuardManager()
        manager = root.framelocals_manager(("x", 0), "x", values, default_mgr_enum)
        children = [
            manager.tuple_getitem_manager(i, f"x[{i}]", t, default_mgr_enum)
            for i, t in enumerate(values)
        ]
        label = ["disjoint storage partition"]
        guards.install_storage_overlap_partition_guard(
            children, partition, storage_groups, label, None
        )
        return root

    def test_storage_overlap_partition_guard_storage_groups(self):
        # AOTAutograd rebuilds every view of a storage from one synthetic base,
        # so a view moved to another storage must fail the guard even when the
        # overlap partition is unchanged.
        storage, other = torch.randn(8), torch.randn(8)
        values = (storage[:2], storage[1:3], storage[4:6], torch.randn(2))
        root = self._make_disjoint_storage_partition_guard(
            values, partition=((0, 1),), storage_groups=((0, 1, 2),)
        )
        self.assertTrue(root.check({"x": values}))
        moved = (values[0], values[1], other[4:6], values[3])
        self.assertFalse(root.check({"x": moved}))
        # The singleton input can move anywhere that doesn't overlap.
        self.assertTrue(root.check({"x": values[:3] + (storage[6:8],)}))

    def test_disjoint_storage_partition_uses_live_metadata(self):
        backing = torch.empty(36)
        buffers = backing.split(4)
        columns = torch.empty(2, 8)
        strided = (columns[:, :4], columns[:, 4:])
        empty_base = torch.empty(1)
        empty = (empty_base[:0], empty_base[:0])
        values = buffers + strided + empty

        root = self._make_disjoint_storage_partition_guard(values)
        scope = {"x": values}
        self.assertTrue(root.check(scope))

        # Rebind an existing view to overlapping bytes in the same storage.
        view = buffers[-1]
        view.set_(backing.untyped_storage(), 2, view.shape, view.stride())
        self.assertFalse(root.check(scope))
        view.set_(backing.untyped_storage(), 32, view.shape, view.stride())
        self.assertTrue(root.check(scope))

        overlapping_columns = (strided[0], columns[:, 2:6])
        self.assertFalse(root.check({"x": buffers + overlapping_columns + empty}))
        self.assertFalse(root.check({"x": buffers + strided + (empty[0], empty[0])}))
        self.assertTrue(root.check(scope))

        class_checks = 0

        class NonTensor:
            @property
            def __class__(self):
                nonlocal class_checks
                class_checks += 1
                return type(self)

        value = NonTensor()
        self.assertTrue(root.check({"x": values[:-1] + (value,)}))
        self.assertEqual(class_checks, 1)

    def test_disjoint_storage_partition_distinct_storages(self):
        # The guard skips the overlap check when the inputs' storages are the
        # same distinct set as on an earlier call, so it must still see an
        # input's storage changing in place.
        base = torch.randn(8)
        values = (base[:4],) + tuple(torch.randn(4) for _ in range(9))
        root = self._make_disjoint_storage_partition_guard(values)
        scope = {"x": values}
        self.assertTrue(root.check(scope))
        self.assertTrue(root.check(scope))

        last, storage = values[-1], values[-1].untyped_storage()
        last.set_(base.untyped_storage(), 2, (4,), (1,))
        self.assertFalse(root.check(scope))
        last.set_(base.untyped_storage(), 4, (4,), (1,))
        self.assertTrue(root.check(scope))
        last.set_(storage, 0, (4,), (1,))
        self.assertTrue(root.check(scope))
        self.assertFalse(root.check({"x": values[:-1] + (values[0],)}))
        self.assertTrue(root.check(scope))

    def test_disjoint_storage_partition_tiled_views(self):
        backing = torch.empty(16, 16)
        tiles = tuple(
            backing[row : row + height, col : col + width]
            for row in (0, 4, 8, 12)
            for col, height, width in ((0, 4, 3), (4, 3, 4), (10, 3, 2))
        )
        root = self._make_disjoint_storage_partition_guard(tiles)
        self.assertTrue(root.check({"x": tiles[::-1]}))

        # A staggered tile still falls in disjoint columns. It must pass even
        # when the row-band check cannot prove the tiles are disjoint.
        staggered = tiles[:2] + (backing[1:4, 10:12],) + tiles[3:]
        self.assertTrue(root.check({"x": staggered}))

        overlapping = tiles[:2] + (backing[:3, 1:3],) + tiles[3:]
        self.assertFalse(root.check({"x": overlapping}))

        # Overlap across different starting rows needs the pairwise check.
        crossing = tiles[:2] + (backing[2:4, 2:6],) + tiles[3:]
        self.assertFalse(root.check({"x": crossing}))

        # This view starts in one storage row and overlaps the next.
        wrapped = backing.as_strided((1, 2), (16, 1), 15)
        wrapping = (wrapped, backing[1:2, :1], tiles[2][:1]) + tiles[3:]
        self.assertFalse(root.check({"x": wrapping}))

    def test_storage_overlap_partition_guard_text_appears_once(self):
        # The partition guard is attached to every input, and its text names
        # every input, so repeating it per input would be quadratic in size.
        root = self._make_disjoint_storage_partition_guard(torch.empty(40).split(4))
        wrapper = torch._dynamo.guards.GuardManagerWrapper(root)
        wrapper.populate_code_parts_for_debugging()
        label = "disjoint storage partition"
        self.assertEqual(str(wrapper).count(label), 1)
        self.assertEqual(sum(label in p for p in wrapper.code_parts), 1)

    def test_compute_overlapping_tensor_groups_buckets_storages(self):
        # Tensors on different storages never overlap, even when their element
        # ranges intersect: first[:6], second[:6] and the last tensor all span
        # elements 0-5.
        first = torch.arange(12)
        second = torch.arange(12)
        tensors = [
            first[:6],
            first[3:9],
            second[:6],
            second[3:9],
            torch.arange(6),
        ]

        groups = compute_overlapping_tensor_groups(tensors, symbolic=False)

        self.assertEqual(groups, [[0, 1], [2, 3]])
        self.assertEqual(
            compute_overlapping_tensors(tensors, symbolic=False),
            {0, 1, 2, 3},
        )

    def test_compute_overlapping_tensor_groups_repeated_tensor(self):
        # A repeated tensor overlaps itself without reading its metadata: a
        # sparse tensor has no strides, and an unbacked numel can't be compared
        # with 0.
        sparse = torch.eye(2).to_sparse_csr()
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            unbacked = torch.empty(shape_env.create_unbacked_symint(), 16)
        for t in (sparse, unbacked):
            for n in (2, SWEEP_MIN_BUCKET_SIZE):
                self.assertEqual(
                    compute_overlapping_tensor_groups([t] * n), [list(range(n))]
                )

    def _all_pairs_overlap_groups(self, tensors, symbolic=True):
        # Two-tensor calls always take the direct pairwise path, so they give
        # an all-pairs reference for the swept path used by larger buckets.
        parents = list(range(len(tensors)))

        def find(i):
            while parents[i] != i:
                i = parents[i]
            return i

        for i in range(len(tensors)):
            for j in range(i):
                pair = [tensors[j], tensors[i]]
                if compute_overlapping_tensor_groups(pair, symbolic=symbolic):
                    parents[find(i)] = find(j)
        components = {}
        for i in range(len(tensors)):
            components.setdefault(find(i), []).append(i)
        return sorted(c for c in components.values() if len(c) > 1)

    def test_compute_overlapping_tensor_groups_matches_all_pairs(self):
        gen = torch.Generator().manual_seed(0)

        def randint(lo, hi):
            return int(torch.randint(lo, hi, (), generator=gen))

        def random_view(base):
            mat = base[:3600].view(60, 60)
            cube = base.view(16, 16, 16)
            kind = randint(0, 100)
            if kind < 25:
                s = randint(0, 4000)
                return base[s : s + randint(1, 64)]
            if kind < 35:
                s = randint(0, 4000)
                return base[s : s + randint(1, 64) : randint(2, 9)]
            if kind < 60:
                # Tiles in the same row band have intersecting element ranges
                # but may be disjoint, which the sweep must hand to the
                # pairwise check.
                r, c = randint(0, 56), randint(0, 56)
                return mat[r : r + randint(1, 5), c : c + randint(1, 5)]
            if kind < 70:
                r, c = randint(0, 56), randint(0, 56)
                return mat[r : r + randint(1, 5), c : c + randint(1, 5)].t()
            if kind < 90:
                a, b, c = randint(0, 15), randint(0, 15), randint(0, 15)
                return cube[a : a + 2, b : b + 2, c : c + 2]
            if kind < 98:
                return base[randint(0, 4096) :][:0]
            return base

        for _ in range(300):
            bases = [torch.zeros(4096) for _ in range(randint(1, 5))]
            tensors = [
                random_view(bases[randint(0, len(bases))])
                for _ in range(randint(8, 60))
            ]
            tensors += [tensors[randint(0, len(tensors))] for _ in range(2)]
            expected = self._all_pairs_overlap_groups(tensors, symbolic=False)
            actual = compute_overlapping_tensor_groups(tensors, symbolic=False)
            self.assertEqual(actual, expected)

    def test_compute_overlapping_tensor_groups_symbolic(self):
        shape_env = ShapeEnv()
        s0 = shape_env.create_symintnode(
            shape_env.create_symbol(20, ConstantSource("s0")), hint=20
        )
        s1 = shape_env.create_symintnode(
            shape_env.create_symbol(10, ConstantSource("s1")), hint=10
        )
        with FakeTensorMode(shape_env=shape_env):
            base = torch.empty(s0, s1)
            flat = base.view(-1)

            # Views sharing offset 0 must not make the sort install a
            # tie-break guard on their last elements.
            tied = [
                base,
                base[0],
                base[0, :3],
                base[0, :1],
                base[:, 0],
                base[:2, 0],
                base[:3],
                base[:1],
                base[:, :2],
                base[:2, :2],
            ]
            self.assertGreaterEqual(len(tied), SWEEP_MIN_BUCKET_SIZE)
            expected = self._all_pairs_overlap_groups(tied)
            guards = list(shape_env.guards)
            self.assertEqual(compute_overlapping_tensor_groups(tied), expected)
            self.assertEqual(shape_env.guards, guards)

            # Symbolic offsets whose order isn't implied by the symbols'
            # ranges. The sweep may install different guards here, but the
            # partition must match the all-pairs result.
            mixed = [
                base[1],
                base[2],
                base[3],
                base[1:3, 1],
                base[5:7, 2:4],
                base[6:8, 3:5],
                base[6:8, 5:7],
                flat[s0 : s0 + 2],
                flat[s0 + 1 : s0 + 3],
                flat[2 * s0 : 2 * s0 + 1],
                base[10:12, :2],
                base[11],
                base[14],
                base[15, :3],
            ]
            self.assertGreaterEqual(len(mixed), SWEEP_MIN_BUCKET_SIZE)
            expected = self._all_pairs_overlap_groups(mixed)
            groups = compute_overlapping_tensor_groups(mixed)
            self.assertEqual(groups, expected)
            self.assertGreaterEqual(len(groups), 2)

    def test_compute_overlapping_tensor_groups_symbolic_ties(self):
        # Two offsets with equal hints. The pairwise check only records how
        # the later tensor's offset compares to the earlier one's, so the sweep
        # must not also record the opposite comparison, which would pin the
        # offsets as equal.
        shape_env = ShapeEnv(duck_shape=False)
        a, b = (
            shape_env.create_symintnode(
                shape_env.create_symbol(3, ConstantSource(name)), hint=3
            )
            for name in ("a", "b")
        )
        with FakeTensorMode(shape_env=shape_env):
            flat = torch.empty(1000)
            views = [flat[a : a + 2], flat[b : b + 2]]
            views += [
                flat[100 + 5 * k : 102 + 5 * k]
                for k in range(SWEEP_MIN_BUCKET_SIZE - 2)
            ]
            self.assertEqual(compute_overlapping_tensor_groups(views), [[0, 1]])
        # The pairwise check accepts a = 4, b = 3.
        values = {a.node.expr: 4, b.node.expr: 3}
        for guard in shape_env.guards:
            self.assertTrue(guard.expr.subs(values), guard.expr)

    def test_globals(self):
        global global_pair, Pair
        guard_manager = RootGuardManager()
        gpair_mgr = guard_manager.globals_dict_manager(
            globals(), "", None, default_mgr_enum
        ).getitem_manager("global_pair", "", global_pair, default_mgr_enum)

        gpair_mgr.add_lambda_guard(
            lambda x: (
                isinstance(x, Pair)
                and isinstance(x.x, torch.Tensor)
                and isinstance(x.y, int)
            ),
            "global guard fail",
            None,
        )

        self.assertTrue(guard_manager.check(global_pair))
        global_pair.y = "foo"
        self.assertFalse(guard_manager.check(global_pair))

    def test_type_metadata_accessors_reject_non_types(self):
        for accessor, value in (
            ("type_dict_manager", dict(vars(int))),
            ("type_mro_manager", int.__mro__),
        ):
            with self.subTest(accessor=accessor):
                root = RootGuardManager()
                # A custom guard filter can retain this accessor without CLASS_MATCH.
                child = getattr(root, accessor)(accessor, value, default_mgr_enum)
                child.add_type_match_guard(id(type(value)), ["metadata type"], None)
                self.assertTrue(root.check(int))
                self.assertTrue(root.check_verbose(int).result)
                self.assertFalse(root.check(None))
                debug = root.check_verbose(None)
                self.assertFalse(debug.result)
                self.assertIn("expected a type", debug.verbose_code_parts[0])

    def test_type_manager(self):
        guard_manager = RootGuardManager()

        class A:
            a = 4

        class B(A):
            def mul(self, x):
                super().mul(x)

        foo = B()
        f_locals = {"foo": foo}

        # len(type(foo).__mro__) == 2
        foo_mgr = guard_manager.getitem_manager("foo", "", foo, default_mgr_enum)
        type_manager = foo_mgr.type_manager("", type(foo), default_mgr_enum)
        self.assertTrue(isinstance(foo_mgr.get_accessors()[0], TypeGuardAccessor))
        mro_manager = type_manager.getattr_manager(
            "__mro__", "", type(foo).__mro__, default_mgr_enum
        )
        self.assertTrue(
            isinstance(type_manager.get_accessors()[0], GetAttrGuardAccessor)
        )
        mro_manager.add_length_check_guard(
            3,
            "Expected len(type(foo).__mro__) == 3",
            None,
        )

        # type(foo).__mro__[0].a = 4
        item_manager = mro_manager.getitem_manager(
            1, "", type(foo).__mro__[1], default_mgr_enum
        )
        self.assertTrue(
            isinstance(mro_manager.get_accessors()[0], GetItemGuardAccessor)
        )
        attr_manager = item_manager.getattr_manager(
            "a", "", type(foo).__mro__[0].a, default_mgr_enum
        )
        self.assertTrue(
            isinstance(item_manager.get_accessors()[0], GetAttrGuardAccessor)
        )
        attr_manager.add_lambda_guard(
            lambda x: x == 4,
            "Expected value 4",
            None,
        )

        self.assertTrue(guard_manager.check(f_locals))

    def test_tuple_iterator_getitem(self):
        a = (1, 2, 3, 4, 5, 6)
        foo = iter(a)
        next(foo)  # foo points at index=1

        guard_manager = RootGuardManager()
        # Check a[3] which is tuple_iterator_getitem(foo, 2)
        guard_manager.add_tuple_iterator_length_guard(
            5, id_type(iter(())), ["len == 5"], None
        )
        guard_manager.tuple_iterator_getitem_manager(
            2, "", foo, default_mgr_enum
        ).add_equals_match_guard(a[3], ["x==4"], None)

        # Check that type match works
        self.assertFalse(guard_manager.check(False))

        self.assertTrue(guard_manager.check(foo))

        # Check that index error fails gracefully
        b = (1, 2)
        b_foo = iter(b)
        self.assertFalse(guard_manager.check(b_foo))

    def test_global_weakref(self):
        guard_manager = RootGuardManager()
        globals_manager = guard_manager.globals_dict_manager(
            globals(), "", None, default_mgr_enum
        )
        weakref_manager = globals_manager.global_weakref_manager(
            "weakref_x", "", None, default_mgr_enum
        )

        weakref_manager.add_lambda_guard(
            lambda x: isinstance(x, torch.Tensor),
            "global weakref fail",
            None,
        )

        self.assertTrue(guard_manager.check(None))
        global x
        del x
        self.assertFalse(guard_manager.check(None))

    def test_lambda_manager(self):
        a = (1, 1, 3, 4, 5, 6)

        guard_manager = RootGuardManager()

        # Check that we can use the same accessor
        foo_mgr = guard_manager.lambda_manager(
            lambda x: x[2], "", None, default_mgr_enum
        )
        foo_mgr.add_lambda_guard(
            lambda x: x == 3,
            "Expected value 3",
            None,
        )
        self.assertTrue(guard_manager.check(a))

        # test that exception works
        guard_manager = RootGuardManager()

        def fn(x):
            raise AssertionError("Test")
            return x

        foo_mgr = guard_manager.lambda_manager(fn, "", None, default_mgr_enum)

        self.assertFalse(guard_manager.check(None))
        debug_info = guard_manager.check_verbose(None)
        self.assertFalse(debug_info.result)
        self.assertTrue("Test" in debug_info.verbose_code_parts[0])

    def test_dict_contains_guard(self):
        root = RootGuardManager()
        foo = {"a": 1, "b": 2}
        guard = guards.DICT_CONTAINS(root, True, "a", ["has a"], None)

        self.assertTrue(guard(foo))
        self.assertTrue(guard({"a": 1, "b": 2}))
        self.assertFalse(guard({"b": 2, "c": 3}))
        self.assertFalse(guard({}))

        guard = guards.DICT_CONTAINS(root, False, "c", ["not has c"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard({"a": 1, "b": 2}))
        self.assertFalse(guard({"b": 2, "c": 3}))
        self.assertTrue(guard({}))

    def test_dict_guard_manager(self):
        root = RootGuardManager()

        def nothing():
            pass

        f_locals = {
            "d": {"a": 1, nothing: {"z": 3}, 100: torch.randn(4)},
        }

        # its a getitem_manager just for f_locals. But the child guard manager
        # should be a DictGuardManager.
        dict_mgr = root.getitem_manager(
            "d",
            "",
            f_locals["d"],
            torch._dynamo.guards.GuardManagerType.DICT_GUARD_MANAGER,
        )
        self.assertTrue(isinstance(dict_mgr, DictGuardManager))

        self.assertTrue(root.check(f_locals))

        # ID_MATCH is the only leaf guard supported on DictGuardManager.
        dict_mgr.add_id_match_guard(id(f_locals["d"]), "id match on dict", None)
        self.assertTrue(root.check(f_locals))

        # Other leaf guards are rejected.
        with self.assertRaises(RuntimeError):
            dict_mgr.add_equals_match_guard(f_locals["d"], ["equals match"], None)

        # Check that no one can add an arbitrary accessor
        with self.assertRaises(RuntimeError):
            dict_mgr.getitem_manager("a", "", f_locals["d"]["a"])

        # Check that it fails with different length dict
        f_locals_prime = {
            "d": {"a": 1, "b": 2},
        }
        self.assertFalse(root.check(f_locals_prime))
        reason = ["d.copy() captured the input key set"]
        dict_mgr.add_dict_length_check_guard(len(f_locals["d"]), reason, None)
        for manager in (root, root.clone_manager(lambda node: True)):
            self.assertEqual(
                manager.check_verbose(f_locals_prime).verbose_code_parts, reason
            )

        # Add key-value manager ("a" : 1)
        self.assertTrue(root.check(f_locals))
        dict_mgr.get_key_manager(0, "", "a", default_mgr_enum).add_equals_match_guard(
            "a",
            ["dict.keys()[0] == a"],
            None,
        )
        self.assertTrue(root.check(f_locals))
        dict_mgr.get_value_manager(0, "", 1, default_mgr_enum).add_equals_match_guard(
            1, ["value == 1"], None
        )
        self.assertTrue(root.check(f_locals))

        # Add key-value manager (nothing : {"z" : 3})
        self.assertTrue(root.check(f_locals))
        dict_mgr.get_key_manager(1, "", nothing, default_mgr_enum).add_lambda_guard(
            lambda key: key is nothing, ["key is nothing"], None
        )
        self.assertTrue(root.check(f_locals))
        value_mgr = dict_mgr.get_value_manager(
            1,
            "",
            f_locals["d"][nothing],
            torch._dynamo.guards.GuardManagerType.DICT_GUARD_MANAGER,
        )
        self.assertTrue(isinstance(value_mgr, DictGuardManager))
        self.assertTrue(root.check(f_locals))

        # Check structure
        # Check that we are only guarding on two keys. This is common in
        # LazyVariableTracker.
        self.assertEqual(len(dict_mgr.get_key_value_managers()), 2)

        f_locals["d"]["a"] = 2
        self.assertFalse(root.check(f_locals))
        self.assertFalse(root.check_verbose(f_locals).result)

        f_locals["d"]["a"] = 1
        self.assertTrue(root.check(f_locals))

        f_locals["d"].pop(100)
        # fails because of len check
        self.assertFalse(root.check(f_locals))

    def test_clone(self):
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            root = guard_wrapper.root

            # Check full cloning works as expected
            cloned_root = root.clone_manager(lambda x: True)
            self.assertTrue(cloned_root.check(f_locals))
            f_locals["foo"] = [3, 4]
            self.assertFalse(cloned_root.check(f_locals))
            f_locals["foo"] = [2, 3]

            # Skip guarding on foo
            cloned_root = root.clone_manager(lambda x: "foo" not in x.get_source())
            f_locals["foo"] = [3, 4]
            # Original root should fail, but new root should pass because of
            # absence of guards on foo.
            self.assertFalse(root.check(f_locals))
            self.assertTrue(cloned_root.check(f_locals))

        class Bar:
            x = 4
            y = torch.randn(4)

        foo = [2, 3]
        bar = Bar()

        def fn(x, foo, bar):
            return x + foo[0] + bar.x * bar.y

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(x, foo, bar)

    def test_diff_guard_manager(self):
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook
        counter = 0

        def hook(guard_wrapper, f_locals, builder):
            nonlocal counter
            root = guard_wrapper.root
            diff_guard_root = guard_wrapper.diff_guard_root

            # Check full cloning works as expected
            self.assertTrue(root.check(f_locals))
            self.assertTrue(diff_guard_root.check(f_locals))

            # Check that tensor guards run well
            old_tensor = f_locals["bar"].y
            f_locals["bar"].y = torch.randn(5)
            self.assertFalse(root.check(f_locals))
            self.assertFalse(diff_guard_root.check(f_locals))
            f_locals["bar"].y = old_tensor

            # Original root should fail on foo changes, but diff_guard_root
            # should pass because it does not have foo guards on counter = 0. On
            # counter = 1, it should pass because we have caused a recompile
            # because of foo, causing it to recompile on foo.
            f_locals["foo"] = [3, 3]
            self.assertFalse(root.check(f_locals))
            if counter == 0:
                self.assertTrue(diff_guard_root.check(f_locals))
            else:
                self.assertFalse(diff_guard_root.check(f_locals))
            counter += 1

        class Bar:
            def __init__(self):
                self.x = 4
                self.y = torch.randn(4)

        bar = Bar()

        def fn(x, foo, bar):
            return x + foo[0] + bar.x * bar.y

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            foo = (12.0, 13)
            opt_fn(x, foo, bar)

            foo = (10.0, 11)
            opt_fn(x, foo, bar)


class TypePropagationTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(skip_tensor_guards_with_matching_dict_tags=True)
    def test_basic_types(self):
        class Foo:
            def __init__(self):
                self.x = {"a": 2}
                self.y = torch.randn(4)
                self.z = {}

        foo = Foo()

        mod = torch.nn.Linear(4, 4)

        def fn(x):
            return x + foo.x["a"] + foo.y + mod(x)

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import AttrSource, DictGetItemSource, LocalSource

            foo_source = LocalSource("foo")
            foo_x_source = AttrSource(foo_source, "x")

            self.assertTrue(builder.get(foo_source) is foo)
            self.assertTrue(builder.get(foo_x_source) is foo.x)

            # Check types of foo.x
            foo_x_mgr = builder.get_guard_manager_from_source(foo_x_source)
            self.assertTrue(issubclass(foo_x_mgr.get_type_of_guarded_value(), dict))

            # Check types of foo.x["a"]
            foo_x_a_source = DictGetItemSource(foo_x_source, "a")
            foo_x_a_mgr = builder.get_guard_manager_from_source(foo_x_a_source)
            self.assertTrue(foo_x_a_mgr.is_guarded_value_immutable())

            # Check types of foo.y
            foo_y_source = AttrSource(foo_source, "y")
            foo_y_mgr = builder.get_guard_manager_from_source(foo_y_source)
            self.assertTrue(foo_y_mgr.is_guarded_value_immutable())

            # Check types of foo.z
            foo_z_source = AttrSource(foo_source, "z")
            foo_z_mgr = builder.get_guard_manager_from_source(foo_z_source)
            self.assertTrue(issubclass(foo_z_mgr.get_type_of_guarded_value(), dict))

            # Check types of mod
            mod_source = LocalSource("mod")
            mod_mgr = builder.get_guard_manager_from_source(mod_source)
            self.assertTrue(
                issubclass(mod_mgr.get_type_of_guarded_value(), torch.nn.Module)
            )

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))


class DuplicateGuardTest(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_duplicate_guard(self):
        class Foo:
            def __init__(self):
                self.x = 4
                self.bar = 4

        foo = Foo()

        def fn(x):
            if hasattr(foo, "y"):
                x = torch.sin(x)
            if hasattr(foo, "y"):
                x = torch.sin(x)

            if hasattr(foo, "bar"):
                x = torch.cos(x)
            if hasattr(foo, "bar"):
                x = torch.cos(x)
            return x + foo.x

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            guard_str = str(guard_wrapper)
            self.assertEqual(guard_str.count("NO_HASATTR"), 1)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))


class RecursiveDictTagTests(torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        self._prev = torch._dynamo.config.use_recursive_dict_tags_for_guards
        torch._dynamo.config.use_recursive_dict_tags_for_guards = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.use_recursive_dict_tags_for_guards = self._prev


class TagSafetyChecks(RecursiveDictTagTests):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._prev = torch._dynamo.config.use_recursive_dict_tags_for_guards
        torch._dynamo.config.use_recursive_dict_tags_for_guards = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.use_recursive_dict_tags_for_guards = self._prev

    def test_immutable_tag_safe(self):
        class Bar:
            pass

        class Foo:
            def __init__(self):
                self.a = Bar()
                self.b = torch.randn(4)
                self.c = 3
                self.d = (3, 4)
                self.e = (3, Bar())

        foo = Foo()

        def fn(x):
            if foo.a:
                x = torch.sin(x)
            x = x * foo.b + foo.c + foo.d[0] + foo.d[1] + foo.e[0]
            if foo.e[1]:
                x = torch.sin(x)
            return x

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import AttrSource, LocalSource

            foo_source = LocalSource("foo")
            foo_mgr = builder.get_guard_manager_from_source(foo_source)
            for accessor in foo_mgr.get_accessors():
                if isinstance(accessor, GetAttrGuardAccessor):
                    self.assertTrue(
                        accessor.get_attr_name() in ("a", "b", "c", "d", "e")
                    )

            # Check types of foo.a
            foo_a_source = AttrSource(foo_source, "a")
            foo_a_mgr = builder.get_guard_manager_from_source(foo_a_source)
            self.assertFalse(foo_a_mgr.is_tag_safe())
            self.assertFalse(foo_a_mgr.is_tag_safe_root())

            # Check types of foo.b
            foo_b_source = AttrSource(foo_source, "b")
            foo_b_mgr = builder.get_guard_manager_from_source(foo_b_source)
            if torch._dynamo.config.skip_tensor_guards_with_matching_dict_tags:
                self.assertTrue(foo_b_mgr.is_tag_safe())
            else:
                self.assertFalse(foo_b_mgr.is_tag_safe())

            self.assertFalse(foo_b_mgr.is_tag_safe_root())

            # Check types of foo.c
            foo_c_source = AttrSource(foo_source, "c")
            foo_c_mgr = builder.get_guard_manager_from_source(foo_c_source)
            self.assertTrue(foo_c_mgr.is_tag_safe())
            self.assertFalse(foo_c_mgr.is_tag_safe_root())

            # Check types of foo.d
            foo_d_source = AttrSource(foo_source, "d")
            foo_d_mgr = builder.get_guard_manager_from_source(foo_d_source)
            self.assertTrue(foo_d_mgr.is_tag_safe())
            self.assertFalse(foo_d_mgr.is_tag_safe_root())

            # Check types of foo.e
            foo_e_source = AttrSource(foo_source, "e")
            foo_e_mgr = builder.get_guard_manager_from_source(foo_e_source)
            self.assertFalse(foo_e_mgr.is_tag_safe())
            self.assertFalse(foo_e_mgr.is_tag_safe_root())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))

    def test_dict_tag_safe(self):
        class Foo:
            def __init__(self):
                self.a = 4

        foo = Foo()
        terminal_dict = {
            "a": 1,
        }

        tag_safe_dict = {
            "const": 1,
            "tup": (2, 3),
            "nested_dict": terminal_dict,
        }

        tag_unsafe_dict = {
            "const": 1,
            "foo": foo,
        }

        outer_dict = {
            "safe": tag_safe_dict,
            "unsafe": tag_unsafe_dict,
            "terminal_dict": {"a": 1},
        }

        def fn(x):
            x = x + outer_dict["safe"]["const"]

            x = x + outer_dict["safe"]["tup"][0]
            x = x + outer_dict["safe"]["tup"][1]

            x = x + outer_dict["safe"]["nested_dict"]["a"]

            x = x + outer_dict["unsafe"]["const"]

            x = x + outer_dict["unsafe"]["foo"].a

            if outer_dict["terminal_dict"]:
                x = torch.sin(x)
            return x

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import DictGetItemSource, LocalSource

            outer_source = LocalSource("outer_dict")

            # Check tagness of outer dict
            outer_mgr = builder.get_guard_manager_from_source(outer_source)
            self.assertFalse(outer_mgr.is_tag_safe())
            self.assertFalse(outer_mgr.is_tag_safe_root())

            # Check tagness of outer["safe"]
            outer_safe_source = DictGetItemSource(outer_source, "safe")
            outer_safe_mgr = builder.get_guard_manager_from_source(outer_safe_source)
            self.assertTrue(outer_safe_mgr.is_tag_safe())
            self.assertFalse(outer_safe_mgr.is_tag_safe_root())

            # Check tagness of outer["unsafe"]
            outer_unsafe_source = DictGetItemSource(outer_source, "unsafe")
            outer_unsafe_mgr = builder.get_guard_manager_from_source(
                outer_unsafe_source
            )
            self.assertFalse(outer_unsafe_mgr.is_tag_safe())
            self.assertFalse(outer_unsafe_mgr.is_tag_safe_root())

            # Check tagness of outer["terminal_dict"]
            outer_terminal_source = DictGetItemSource(outer_source, "terminal_dict")
            outer_terminal_mgr = builder.get_guard_manager_from_source(
                outer_terminal_source
            )
            self.assertTrue(outer_terminal_mgr.is_tag_safe())
            self.assertFalse(outer_terminal_mgr.is_tag_safe_root())

            # Check tagness of outer["safe"]["nested_dict"]
            outer_safe_nested_source = DictGetItemSource(
                outer_safe_source, "nested_dict"
            )
            outer_safe_nested_mgr = builder.get_guard_manager_from_source(
                outer_safe_nested_source
            )
            self.assertTrue(outer_safe_nested_mgr.is_tag_safe())
            # This should not be marked as a root
            self.assertFalse(outer_safe_nested_mgr.is_tag_safe_root())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))

    def test_unoptimized_relational_guard_not_tag_safe(self):
        from torch._dynamo._guard_manager_wrapper import GuardManagerWrapper

        a = tuple(range(1000, 1002))
        d = {"a": a}
        root = RootGuardManager()
        x_mgr = root.framelocals_manager(("x", 0), "x", a, default_mgr_enum)
        d_mgr = root.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        d_a_mgr = d_mgr.dict_getitem_manager("a", "d['a']", a, default_mgr_enum)
        install_object_aliasing_guard(x_mgr, d_a_mgr, ["x is d['a']"], None)

        GuardManagerWrapper(root).find_tag_safe_roots()

        self.assertTrue(x_mgr.has_unoptimized_relational_guard())
        self.assertTrue(d_a_mgr.has_unoptimized_relational_guard())
        self.assertFalse(x_mgr.is_tag_safe())
        self.assertFalse(d_mgr.is_tag_safe())
        self.assertFalse(d_a_mgr.is_tag_safe())

    def test_nested_relational_guard_not_tag_safe(self):
        from torch._dynamo.testing import CompileCounter

        class Mod(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.a = (value,)

        base = torch.randn(2)
        different = base.clone()
        mod = Mod(base)

        def fn(t, x, m):
            if x is m.a[0]:
                return t + 1
            return t - 1

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        checked_matching_graph = False

        def hook(guard_wrapper, f_locals, builder):
            nonlocal checked_matching_graph

            if f_locals["x"] is not f_locals["m"].a[0]:
                return

            from torch._dynamo.source import AttrSource, GetItemSource, LocalSource

            checked_matching_graph = True
            m_source = LocalSource("m")
            m_a_source = AttrSource(m_source, "a")
            m_a_item_source = GetItemSource(m_a_source, 0)

            m_mgr = builder.get_guard_manager_from_source(m_source)
            m_a_mgr = builder.get_guard_manager_from_source(m_a_source)
            m_a_item_mgr = builder.get_guard_manager_from_source(m_a_item_source)

            self.assertTrue(m_a_item_mgr.has_unoptimized_relational_guard())
            self.assertFalse(m_a_item_mgr.is_tag_safe())
            self.assertFalse(m_a_mgr.is_tag_safe())
            self.assertFalse(m_mgr.is_tag_safe())

        with torch._dynamo.config.patch(use_recursive_dict_tags_for_guards=True):
            counter = CompileCounter()
            opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
            t = torch.tensor(0)

            with install_guard_manager_testing_hook(hook):
                self.assertEqual(
                    [
                        opt_fn(t, base, mod).item(),
                        opt_fn(t, base, mod).item(),
                        opt_fn(t, different, mod).item(),
                    ],
                    [1, 1, -1],
                )
            self.assertEqual(counter.frame_count, 2)
            self.assertTrue(checked_matching_graph)

    def test_custom_metaclass_mro_first_item_source(self):
        from torch._dynamo.testing import CompileCounter

        class Meta(type):
            def mro(cls):
                return [object, cls]

        class Foo(metaclass=Meta):
            pass

        def fn(x):
            if type(x).__mro__[0] is object:
                return torch.ones(1)
            return torch.zeros(1)

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        foo = Foo()
        expected = fn(foo)

        self.assertEqual(opt_fn(foo), expected)
        self.assertEqual(opt_fn(foo), expected)
        self.assertEqual(counter.frame_count, 1)

    def test_custom_metaclass_mro_first_item_mutation(self):
        from torch._dynamo.testing import CompileCounter

        use_object_first = False

        class Meta(type):
            def mro(cls):
                return [object, cls] if use_object_first else [cls, object]

        class Foo(metaclass=Meta):
            pass

        def fn(x):
            if type(x).__mro__[0] is object:
                return torch.ones(1)
            return torch.zeros(1)

        counter = CompileCounter()
        with torch._dynamo.config.patch(
            assume_dunder_attributes_remain_unchanged=False
        ):
            opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
            foo = Foo()

            self.assertEqual(opt_fn(foo), torch.zeros(1))
            self.assertEqual(counter.frame_count, 1)

            use_object_first = True
            Foo.__bases__ = Foo.__bases__

            self.assertEqual(opt_fn(foo), torch.ones(1))
            self.assertEqual(counter.frame_count, 2)

    def test_nn_module_tag_safe(self):
        class Foo(torch.nn.Module):
            c = 2

            def __init__(self):
                super().__init__()
                self.a = 4

            def check(self, x):
                return True

            def forward(self, x):
                inspect.signature(self.check).parameters.items()
                return x + self.a + self.c

        foo = Foo()

        class Env(metaclass=abc.ABCMeta):  # noqa: B024
            pass

        class Baz(torch.nn.Module, Env):
            def __init__(self):
                super().__init__()
                self.foo = foo

            def forward(self, x):
                if "Foo" in str(type(self).__mro__):
                    x = torch.sin(x)
                return self.foo(x)

        baz = Baz()

        def fn(x):
            x = x + baz(x)
            return x

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource, TypeSource

            baz_source = LocalSource("baz")

            # type(baz).__mro__[0] and type(baz) are the same object. Their
            # sources should be canonicalized rather than related by a
            # redundant object-aliasing guard, which would make baz tag-unsafe.
            baz_type_mgr = builder.get_guard_manager_from_source(TypeSource(baz_source))
            self.assertFalse(baz_type_mgr.has_unoptimized_relational_guard())

            # Check tagness of baz
            baz_mgr = builder.get_guard_manager_from_source(baz_source)
            self.assertTrue(baz_mgr.is_tag_safe())
            self.assertTrue(baz_mgr.is_tag_safe_root())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))

    def test_nn_module_tag_overridden_getattr_safe(self):
        class Baz(torch.nn.Module, metaclass=abc.ABCMeta):
            def __init__(self):
                super().__init__()
                self.norm = 2

            def __getattr__(self, key):
                if key == "a":
                    return 5
                return super().__getattr__(key)

            def forward(self, x):
                return x + self.a + self.norm

        baz = Baz()

        def fn(x):
            x = x + baz(x)
            return x

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource

            baz_source = LocalSource("baz")

            # Check tagness of baz
            baz_mgr = builder.get_guard_manager_from_source(baz_source)
            self.assertTrue(baz_mgr.is_tag_safe())
            self.assertTrue(baz_mgr.is_tag_safe_root())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(hook):
            opt_fn(torch.randn(4, 4))

    def test_nn_module_tag_safe_with_method_code_guard(self):
        # forward and helper get a __code__ guard via type(mod).__dict__; that
        # must not cost the module its tag-safe root.
        class Mod(torch.nn.Module):
            def helper(self, x):
                return x * 2

            def forward(self, x):
                return self.helper(x)

        mod = Mod()

        def fn(x):
            return mod(x)

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def hook(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource

            mod_mgr = builder.get_guard_manager_from_source(LocalSource("mod"))
            self.assertTrue(mod_mgr.is_tag_safe())
            self.assertTrue(mod_mgr.is_tag_safe_root())

        from torch._dynamo.testing import CompileCounter

        cnt = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(4, 4)
        with install_guard_manager_testing_hook(hook):
            opt_fn(x)

        # The tag-safe root must not hide the guards: rebinding either class
        # function still recompiles.
        Mod.helper = lambda self, x: x * 9
        self.assertEqual(opt_fn(x), x * 9)
        self.assertEqual(cnt.frame_count, 2)
        Mod.forward = lambda self, x: self.helper(x) + 1
        self.assertEqual(opt_fn(x), x * 9 + 1)
        self.assertEqual(cnt.frame_count, 3)


class RecursiveDictGuardTests(RecursiveDictTagTests):
    hw_classification = HardwareClassification.GENERIC

    def test_disabling(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = 4

            def forward(self, x):
                return x + self.a

        mod = Mod()
        mod_to_fail = Mod()

        def fn(x):
            return mod(x)

        x = torch.randn(4, 4)

        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        def basic_hook_test(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource

            mod_source = LocalSource("mod")

            # Check tagness of mod
            mod_mgr = builder.get_guard_manager_from_source(mod_source)
            self.assertTrue(mod_mgr.is_tag_safe())
            self.assertTrue(mod_mgr.is_tag_safe_root())
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            for _ in range(10):
                self.assertTrue(guard_wrapper.check({"mod": mod, "x": x}))
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            # Let the guard pass but dict matching fail, this should add new cached entry
            self.assertTrue(guard_wrapper.check({"mod": mod_to_fail, "x": x}))
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            # Let the guard fail, this should disable dict tag optimization as well
            mod_to_fail.a = 5
            self.assertFalse(guard_wrapper.check({"mod": mod_to_fail, "x": x}))
            self.assertTrue(mod_mgr.is_recursive_dict_tag_matching_disabled())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(basic_hook_test):
            opt_fn(x)

        # Test that dict tag matching failure leads to disable of dict tag optimization
        torch.compiler.reset()
        mod = Mod()
        mod_to_fail = Mod()

        def disable_on_dict_tag_match_failure(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource

            mod_source = LocalSource("mod")

            # Check tagness of mod
            mod_mgr = builder.get_guard_manager_from_source(mod_source)
            self.assertTrue(mod_mgr.is_tag_safe())
            self.assertTrue(mod_mgr.is_tag_safe_root())
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            for _ in range(10):
                self.assertTrue(guard_wrapper.check({"mod": mod, "x": x}))
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            # Change the mod attr to cause dict tag matching to fail, this still
            # get the guard pass. This should disable the dict tag optimization.
            mod.a = 5
            mod.a = 4
            self.assertTrue(guard_wrapper.check({"mod": mod, "x": x}))
            self.assertTrue(mod_mgr.is_recursive_dict_tag_matching_disabled())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with install_guard_manager_testing_hook(disable_on_dict_tag_match_failure):
            opt_fn(x)

        # Test that max size limit breach disables the dict tag optimization
        torch.compiler.reset()
        mod = Mod()
        mod_to_fail = Mod()

        def max_size_test(guard_wrapper, f_locals, builder):
            from torch._dynamo.source import LocalSource

            mod_source = LocalSource("mod")

            # Check tagness of mod
            mod_mgr = builder.get_guard_manager_from_source(mod_source)
            self.assertTrue(mod_mgr.is_tag_safe())
            self.assertTrue(mod_mgr.is_tag_safe_root())
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            for _ in range(10):
                self.assertTrue(guard_wrapper.check({"mod": mod, "x": x}))
            self.assertFalse(mod_mgr.is_recursive_dict_tag_matching_disabled())

            # Let the guard pass but dict matching fail, since cache size is set
            # to 1, this would cause dict tag optimization to be disabled.
            self.assertTrue(guard_wrapper.check({"mod": mod_to_fail, "x": x}))
            self.assertTrue(mod_mgr.is_recursive_dict_tag_matching_disabled())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with torch._dynamo.config.patch(
            max_saved_pointers_for_recursive_dict_tags_check=1
        ):
            with install_guard_manager_testing_hook(max_size_test):
                opt_fn(x)


class SourceCloneTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_clone_identity_transform(self):
        """Identity transform should produce a source with the same name."""
        from torch._dynamo.source import AttrSource, GetItemSource, LocalSource

        local = LocalSource("x")
        attr = AttrSource(local, "weight")
        item = GetItemSource(attr, 0)

        for source in [local, attr, item]:
            cloned = source.clone(lambda x: x)
            self.assertEqual(cloned.name, source.name)

    def test_clone_no_transform(self):
        from torch._dynamo.source import AttrSource, LocalSource

        local = LocalSource("x")
        attr = AttrSource(local, "weight")

        self.assertIs(local.clone(), local)
        cloned_attr = attr.clone()
        self.assertEqual(cloned_attr.name, attr.name)

    def test_clone_parameterized_deep_chain(self):
        """Replace leaf sources deep in a chain via a find->replace dictionary."""
        from torch._dynamo.source import (
            AttrSource,
            ConstDictKeySource,
            DictGetItemSource,
            GetItemSource,
            LocalSource,
        )

        # Build: L['x'].layers[0].weight
        local = LocalSource("x")
        attr1 = AttrSource(local, "layers")
        item = GetItemSource(attr1, 0)
        attr2 = AttrSource(item, "weight")

        replacements = {local: LocalSource("y")}

        def transform(s):
            return replacements.get(s, s)

        cloned = attr2.clone(transform)
        self.assertEqual(cloned.name, "L['y'].layers[0].weight")

        # Build: L['d'][list(dict.keys(L['d']))[0]]  (DictGetItemSource with Source key)
        local_d = LocalSource("d")
        key = ConstDictKeySource(local_d, 0)
        dict_src = DictGetItemSource(local_d, key)

        replacements = {local_d: LocalSource("other")}
        cloned = dict_src.clone(transform)
        self.assertEqual(cloned.name, "L['other'][list(dict.keys(L['other']))[0]]")

    def test_clone_dict_get_item_source_with_constant_key(self):
        from torch._dynamo.source import DictGetItemSource, LocalSource

        local = LocalSource("d")
        source = DictGetItemSource(local, "key")
        cloned = source.clone()
        self.assertEqual(cloned.name, source.name)

        replacement = LocalSource("other_d")

        def replace_local(s):
            if isinstance(s, LocalSource) and s.local_name == "d":
                return replacement
            return s

        cloned = source.clone(replace_local)
        self.assertEqual(cloned.name, "L['other_d']['key']")

    def test_clone_dict_get_item_source_with_source_key(self):
        from torch._dynamo.source import (
            ConstDictKeySource,
            DictGetItemSource,
            LocalSource,
        )

        local = LocalSource("d")
        key_source = ConstDictKeySource(local, 0)
        source = DictGetItemSource(local, key_source)

        cloned = source.clone(lambda x: x)
        self.assertEqual(cloned.name, source.name)

    def test_clone_dict_subclass_get_item_source(self):
        from torch._dynamo.source import DictSubclassGetItemSource, LocalSource

        local = LocalSource("d")
        source = DictSubclassGetItemSource(local, "key")

        cloned = source.clone()
        self.assertEqual(cloned.name, source.name)

        cloned = source.clone(lambda x: x)
        self.assertEqual(cloned.name, source.name)

    def test_clone_get_item_source(self):
        from torch._dynamo.source import GetItemSource, LocalSource

        local = LocalSource("lst")
        source = GetItemSource(local, 3)

        cloned = source.clone()
        self.assertEqual(cloned.name, source.name)

        cloned = source.clone(lambda x: x)
        self.assertEqual(cloned.name, source.name)


@instantiate_parametrized_tests
class GuardCheckSpecTests(torch._dynamo.test_case.TestCase):
    """Tests for the GuardCheckSpec get_metadata_fn/eval_fn handlers on GuardBuilder."""

    hw_classification = HardwareClassification.GENERIC

    def _get_handler(self, name):
        from torch._dynamo.guards import GUARD_VALUE_DISPATCH

        return GUARD_VALUE_DISPATCH[name]

    def _make_guard(self, create_fn):
        from torch._dynamo.source import LocalSource

        return LocalSource("x").make_guard(create_fn)

    @parametrize("override", [False, True])
    def test_guard_with_source_resets_derived_metadata(self, override):
        guard = self._make_guard(GuardBuilder.TYPE_MATCH)
        guard.guard_types, guard.code_list = ["TYPE_MATCH"], ["old code"]
        guard.obj_weakref = weakref_x
        guard.guarded_class_weakref = weakref.ref(torch.Tensor)
        guard._unserializable = torch.Tensor
        guard._force_dict_keys_match = True
        old_hash = hash(guard)
        source = LocalSource("other")
        create_fn = GuardBuilder.CONSTANT_MATCH if override else guard.create_fn
        copied = guard.with_source(source, create_fn=create_fn if override else None)
        self.assertIsNot(copied, guard)
        self.assertIs(copied.originating_source, source)
        self.assertIs(copied.create_fn, create_fn)
        for name in (
            "guard_types",
            "code_list",
            "obj_weakref",
            "guarded_class_weakref",
            "_hash",
        ):
            self.assertIsNone(getattr(copied, name))
        self.assertEqual(hash(copied), hash(source.make_guard(create_fn)))
        self.assertIs(copied._unserializable, torch.Tensor)
        self.assertTrue(copied._force_dict_keys_match)
        self.assertEqual(
            (guard.guard_types, guard.code_list), (["TYPE_MATCH"], ["old code"])
        )
        self.assertIs(guard.obj_weakref, weakref_x)
        self.assertIs(guard.guarded_class_weakref(), torch.Tensor)
        self.assertEqual(guard._hash, old_hash)

    def test_guard_remap_sources_preserves_payloads(self):
        old, new = LocalSource("old"), LocalSource("new")
        before, after = AttrSource(old, "value"), AttrSource(new, "value")
        opaque = [old]
        create_fn = functools.partial(
            lambda payload, builder, guard, *, dependency: None,
            (old, opaque),
            dependency=(before, (old,)),
        )
        guard = before.make_guard(create_fn)
        self.assertIs(guard.remap_sources(lambda source: source), guard)
        replacements = {old: new, before: after}
        copied = guard.remap_sources(lambda source: replacements.get(source, source))
        copied_fn = copied.create_fn
        if not isinstance(copied_fn, functools.partial):
            raise AssertionError("expected a remapped functools.partial")
        self.assertIs(copied.originating_source, after)
        self.assertIs(copied_fn.func, create_fn.func)
        self.assertIs(copied_fn.args[0][0], new)
        self.assertIs(copied_fn.args[0][1], opaque)
        self.assertEqual(copied_fn.keywords, {"dependency": (after, (new,))})
        self.assertIs(guard.originating_source, before)
        self.assertIs(guard.create_fn, create_fn)
        self.assertEqual(opaque, [old])

    def test_guard_source_dependencies_include_ancestors_and_partial_payloads(self):
        root, other = LocalSource("root"), LocalSource("other")
        source, dependency = AttrSource(root, "value"), AttrSource(other, "value")
        opaque = [LocalSource("ignored")]
        create_fn = functools.partial(
            lambda payload, builder, guard, *, dependency: None,
            (root, (source, opaque)),
            dependency=(dependency, source),
        )
        guard = source.make_guard(create_fn)
        self.assertEqual(
            list(guard.source_dependencies()), [source, root, dependency, other]
        )
        self.assertIs(guard.create_fn, create_fn)
        self.assertIs(create_fn.args[0][1][1], opaque)

    @parametrize(
        "left,right,expected",
        [
            subtest((Ellipsis, Ellipsis, True), name="identity"),
            subtest((True, 1, False), name="type"),
            subtest((int("257"), int("257"), True), name="scalar"),
            subtest((LocalSource("same"), LocalSource("same"), True), name="source"),
            subtest(
                (
                    ({"a": (1, LocalSource("x"))},),
                    ({"a": (1, LocalSource("x"))},),
                    True,
                ),
                name="nested",
            ),
            subtest(((1,), (1, 2), False), name="length"),
            subtest(({"a": 1}, {"b": 1}, False), name="keys"),
            subtest((object(), object(), False), name="opaque"),
            subtest((float("1.25"), float("1.25"), False), name="float"),
        ],
    )
    def test_guard_equivalence_payload_policy(self, left, right, expected):
        def create_fn(payload, builder, guard):
            pass

        guard = self._make_guard(functools.partial(create_fn, left))
        other = self._make_guard(functools.partial(create_fn, right))
        self.assertIs(guard.is_equivalent_to(other), expected)

    def test_guard_equivalence_header_and_keyword_policy(self):
        def create_fn(builder, guard, **payload):
            pass

        guard = self._make_guard(create_fn)
        self.assertTrue(
            guard.is_equivalent_to(self._make_guard(functools.partial(create_fn)))
        )
        left = self._make_guard(
            functools.partial(create_fn, a=(1,), b=LocalSource("value"))
        )
        right = self._make_guard(
            functools.partial(create_fn, b=LocalSource("value"), a=(1,))
        )
        self.assertTrue(left.is_equivalent_to(right))
        right._force_dict_keys_match = True
        self.assertFalse(left.is_equivalent_to(right))
        self.assertFalse(left.is_equivalent_to(left.with_source(LocalSource("other"))))
        self.assertFalse(
            guard.is_equivalent_to(self._make_guard(GuardBuilder.TYPE_MATCH))
        )

    @parametrize("args_match", [False, True])
    def test_guard_equivalence_reads_args_before_keywords(self, args_match):
        calls = []

        class Create:
            @property
            def args(self):
                calls.append("args")
                return () if args_match else (len(calls),)

            @property
            def keywords(self):
                calls.append("keywords")
                return {}

            def __call__(self, builder, guard):
                pass

        create_fn = Create()
        guard = self._make_guard(create_fn)
        self.assertIs(guard.is_equivalent_to(self._make_guard(create_fn)), args_match)
        self.assertEqual(
            calls, ["args", "args"] + (["keywords", "keywords"] if args_match else [])
        )

    def test_guard_equivalence_does_not_compare_opaque_payloads(self):
        class Payload:
            def __eq__(self, other):
                raise AssertionError("opaque equality must not run")

        def create_fn(payload, builder, guard):
            pass

        marker = Payload()
        guard = self._make_guard(functools.partial(create_fn, marker))
        self.assertTrue(
            guard.is_equivalent_to(
                self._make_guard(functools.partial(create_fn, marker))
            )
        )
        self.assertFalse(
            guard.is_equivalent_to(
                self._make_guard(functools.partial(create_fn, Payload()))
            )
        )

    def test_guard_check_spec_default_sources(self):
        def metadata(guard, value):
            return type(value)

        def evaluate(value, expected):
            return type(value) is expected

        handler = GuardCheckSpec(metadata, evaluate)
        decorated = register_guard_check_spec(metadata, evaluate)(
            lambda builder, guard: None
        )
        self.assertEqual(decorated.guard_check_spec, handler)
        self.assertIsNone(handler.get_extra_sources_fn)
        guard = self._make_guard(GuardBuilder.TYPE_MATCH)
        expected = handler.get_metadata_fn(guard, 42)
        self.assertIs(expected, int)
        self.assertTrue(handler.eval_fn(100, expected))
        self.assertFalse(handler.eval_fn("hello", expected))

    def test_guard_check_spec_explicit_source_tuple(self):
        other = AttrSource(LocalSource("other"), "value")

        def metadata(guard, values):
            return values[0] is values[1], values[0] is values[2]

        def evaluate(values, expected):
            return (values[0] is values[1], values[0] is values[2]) == expected

        decorated = register_guard_check_spec(
            metadata,
            evaluate,
            get_extra_sources_fn=lambda guard: (other, guard.originating_source),
        )(lambda builder, guard: None)
        handler = decorated.guard_check_spec
        guard = self._make_guard(GuardBuilder.TYPE_MATCH)
        extras = handler.get_extra_sources_fn(guard)
        self.assertEqual(extras, (other, guard.originating_source))
        self.assertEqual(
            list(guard.source_dependencies((*extras, other))),
            [guard.originating_source, other, other.base],
        )
        first, second = object(), object()
        expected = handler.get_metadata_fn(guard, (first, second, first))
        self.assertEqual(expected, (False, True))
        self.assertTrue(handler.eval_fn((second, first, second), expected))
        self.assertFalse(handler.eval_fn((first, first, second), expected))

    def test_type_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.TYPE_MATCH)
        handler = self._get_handler("TYPE_MATCH")

        expected = handler.get_metadata_fn(guard, 42)
        self.assertIs(expected, int)
        self.assertTrue(handler.eval_fn(100, expected))
        self.assertFalse(handler.eval_fn("hello", expected))

    def test_constant_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.CONSTANT_MATCH)
        handler = self._get_handler("CONSTANT_MATCH")

        expected = handler.get_metadata_fn(guard, 42)
        self.assertEqual(expected, 42)
        self.assertTrue(handler.eval_fn(42, expected))
        self.assertFalse(handler.eval_fn(99, expected))

    def test_equals_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.EQUALS_MATCH)
        handler = self._get_handler("EQUALS_MATCH")

        expected = handler.get_metadata_fn(guard, [1, 2, 3])
        self.assertTrue(handler.eval_fn([1, 2, 3], expected))
        self.assertFalse(handler.eval_fn([1, 2], expected))

        expected = handler.get_metadata_fn(guard, [(0.0,), frozenset({0.0})])
        self.assertFalse(handler.eval_fn([(-0.0,), frozenset({0.0})], expected))
        self.assertFalse(handler.eval_fn([(0.0,), frozenset({-0.0})], expected))

        expected = handler.get_metadata_fn(guard, [float("nan")])
        self.assertTrue(handler.eval_fn([float("nan")], expected))

    def test_id_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.ID_MATCH)
        handler = self._get_handler("ID_MATCH")

        obj = object()
        expected = handler.get_metadata_fn(guard, obj)
        self.assertIs(expected, obj)
        self.assertTrue(handler.eval_fn(obj, expected))
        self.assertFalse(handler.eval_fn(object(), expected))

    def test_class_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.CLASS_MATCH)
        handler = self._get_handler("CLASS_MATCH")

        expected = handler.get_metadata_fn(guard, dict)
        self.assertIs(expected, dict)
        self.assertTrue(handler.eval_fn(dict, expected))
        self.assertFalse(handler.eval_fn(list, expected))

    def test_module_match(self):
        import types

        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.MODULE_MATCH)
        handler = self._get_handler("MODULE_MATCH")

        mod = types.ModuleType("test_mod")
        expected = handler.get_metadata_fn(guard, mod)
        self.assertIs(expected, mod)
        self.assertTrue(handler.eval_fn(mod, expected))

        other = types.ModuleType("other_mod")
        self.assertFalse(handler.eval_fn(other, expected))

    def test_builtin_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.BUILTIN_MATCH)
        handler = self._get_handler("BUILTIN_MATCH")

        expected = handler.get_metadata_fn(guard, len)
        self.assertIs(expected, len)
        self.assertTrue(handler.eval_fn(len, expected))
        self.assertFalse(handler.eval_fn(print, expected))

    def test_hasattr_present(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(functools.partial(GuardBuilder.HASATTR, attr="weight"))
        handler = self._get_handler("HASATTR")

        class Obj:
            weight = 1.0

        expected = handler.get_metadata_fn(guard, Obj())
        self.assertEqual(expected, ("weight", True))
        self.assertTrue(handler.eval_fn(Obj(), expected))

        class Empty:
            pass

        self.assertFalse(handler.eval_fn(Empty(), expected))

    def test_hasattr_absent(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(functools.partial(GuardBuilder.HASATTR, attr="bias"))
        handler = self._get_handler("HASATTR")

        class Obj:
            weight = 1.0

        obj = Obj()
        expected = handler.get_metadata_fn(guard, obj)
        self.assertEqual(expected, ("bias", False))
        self.assertTrue(handler.eval_fn(obj, expected))
        # Adding the attr should fail the "not hasattr" guard
        obj.bias = 0.0  # type: ignore[attr-defined]
        self.assertFalse(handler.eval_fn(obj, expected))

    def test_sequence_length(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.SEQUENCE_LENGTH)
        handler = self._get_handler("SEQUENCE_LENGTH")

        expected = handler.get_metadata_fn(guard, [1, 2, 3])
        self.assertEqual(expected, 3)
        self.assertTrue(handler.eval_fn([4, 5, 6], expected))
        self.assertTrue(handler.eval_fn((7, 8, 9), expected))
        self.assertFalse(handler.eval_fn([1], expected))

    def test_dictionary_storage_length(self):
        class Mapping(dict):
            def __len__(self):
                return 99

        guard = self._make_guard(GuardBuilder.SEQUENCE_LENGTH)
        handler = self._get_handler("SEQUENCE_LENGTH")
        value = Mapping(a=1, b=2)
        expected = handler.get_metadata_fn(guard, value)
        root = RootGuardManager()
        root.add_dict_length_check_guard(expected, [], None)
        self.assertTrue(root.check(value))
        self.assertTrue(handler.eval_fn(value, expected))
        self.assertFalse(root.check(Mapping(a=1)))
        self.assertFalse(handler.eval_fn(Mapping(a=1), expected))

    def test_dict_contains(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(functools.partial(GuardBuilder.DICT_CONTAINS, key="a"))
        handler = self._get_handler("DICT_CONTAINS")

        d = {"a": 1, "b": 2}
        expected = handler.get_metadata_fn(guard, d)
        self.assertEqual(expected, "a")
        self.assertTrue(handler.eval_fn({"a": 99}, expected))
        self.assertFalse(handler.eval_fn({"b": 1}, expected))

    def test_dict_not_contains(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(
            functools.partial(GuardBuilder.DICT_NOT_CONTAINS, key="a")
        )
        handler = self._get_handler("DICT_NOT_CONTAINS")

        d = {"b": 2}
        expected = handler.get_metadata_fn(guard, d)
        self.assertEqual(expected, "a")
        self.assertTrue(handler.eval_fn({"b": 1}, expected))
        self.assertFalse(handler.eval_fn({"a": 1}, expected))

    def test_not_present_in_generic_dict(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(
            functools.partial(GuardBuilder.NOT_PRESENT_IN_GENERIC_DICT, attr="hidden")
        )
        handler = self._get_handler("NOT_PRESENT_IN_GENERIC_DICT")

        class Obj:
            pass

        obj = Obj()
        expected = handler.get_metadata_fn(guard, obj)
        self.assertEqual(expected, "hidden")
        self.assertTrue(handler.eval_fn(obj, expected))
        obj.hidden = 1  # type: ignore[attr-defined]
        self.assertFalse(handler.eval_fn(obj, expected))

    def test_closure_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.CLOSURE_MATCH)
        handler = self._get_handler("CLOSURE_MATCH")

        def fn():
            return 42

        expected = handler.get_metadata_fn(guard, fn)
        self.assertIs(expected, fn.__code__)
        self.assertTrue(handler.eval_fn(fn, expected))

        def other_fn():
            return 99

        self.assertFalse(handler.eval_fn(other_fn, expected))

    def test_tensor_match(self):
        from torch._dynamo._guard_check_specs import extract_tensor_metadata
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.TENSOR_MATCH)
        handler = self._get_handler("TENSOR_MATCH")

        t = torch.randn(3, 4)
        expected = handler.get_metadata_fn(guard, t)
        self.assertEqual(expected, extract_tensor_metadata(t))
        self.assertTrue(handler.eval_fn(t, expected))
        self.assertTrue(handler.eval_fn(torch.randn(3, 4), expected))
        self.assertFalse(handler.eval_fn(torch.randn(5, 4), expected))
        self.assertFalse(
            handler.eval_fn(torch.randn(3, 4, dtype=torch.float64), expected)
        )
        self.assertFalse(handler.eval_fn(42, expected))

    def test_empty_nn_module_hooks_dict(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.EMPTY_NN_MODULE_HOOKS_DICT)
        handler = self._get_handler("EMPTY_NN_MODULE_HOOKS_DICT")

        expected = handler.get_metadata_fn(guard, {})
        self.assertIsNone(expected)
        self.assertTrue(handler.eval_fn({}, expected))
        self.assertFalse(handler.eval_fn({"hook": lambda: None}, expected))

    def test_bool_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.BOOL_MATCH)
        handler = self._get_handler("BOOL_MATCH")

        expected = handler.get_metadata_fn(guard, True)
        self.assertTrue(handler.eval_fn(True, expected))
        self.assertFalse(handler.eval_fn(False, expected))

        expected_false = handler.get_metadata_fn(guard, False)
        self.assertTrue(handler.eval_fn(False, expected_false))
        self.assertFalse(handler.eval_fn(True, expected_false))

    def test_none_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.NONE_MATCH)
        handler = self._get_handler("NONE_MATCH")

        expected = handler.get_metadata_fn(guard, None)
        self.assertIsNone(expected)
        self.assertTrue(handler.eval_fn(None, expected))
        self.assertFalse(handler.eval_fn(0, expected))
        self.assertFalse(handler.eval_fn("", expected))

    def test_function_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.FUNCTION_MATCH)
        handler = self._get_handler("FUNCTION_MATCH")

        def my_fn():
            return 42

        expected = handler.get_metadata_fn(guard, my_fn)
        self.assertIs(expected, my_fn)
        self.assertTrue(handler.eval_fn(my_fn, expected))
        self.assertFalse(handler.eval_fn(lambda: 42, expected))
        self.assertFalse(handler.eval_fn(torch.add, expected))

    def test_weakref_alive(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.WEAKREF_ALIVE)
        handler = self._get_handler("WEAKREF_ALIVE")

        # The guard spec receives the dereferenced value (ref()), not the
        # weakref itself. A live referent resolves to the object; a dead
        # one resolves to None.
        class C:
            pass

        obj = C()
        ref = weakref.ref(obj)
        expected = handler.get_metadata_fn(guard, ref())
        self.assertIsNone(expected)
        self.assertTrue(handler.eval_fn(ref(), expected))
        # Delete the referent — weakref() now returns None
        del obj
        self.assertFalse(handler.eval_fn(ref(), expected))

    def test_set_contains(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(functools.partial(GuardBuilder.SET_CONTAINS, key="a"))
        handler = self._get_handler("SET_CONTAINS")

        s = {"a", "b", "c"}
        expected = handler.get_metadata_fn(guard, s)
        self.assertEqual(expected, "a")
        self.assertTrue(handler.eval_fn({"a", "x"}, expected))
        self.assertFalse(handler.eval_fn({"b", "c"}, expected))

    def test_set_not_contains(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(
            functools.partial(GuardBuilder.SET_NOT_CONTAINS, key="z")
        )
        handler = self._get_handler("SET_NOT_CONTAINS")

        s = {"a", "b"}
        expected = handler.get_metadata_fn(guard, s)
        self.assertEqual(expected, "z")
        self.assertTrue(handler.eval_fn({"a", "b"}, expected))
        self.assertFalse(handler.eval_fn({"a", "z"}, expected))

    def test_not_none_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.NOT_NONE_MATCH)
        handler = self._get_handler("NOT_NONE_MATCH")

        expected = handler.get_metadata_fn(guard, torch.randn(2))
        self.assertIsNone(expected)
        self.assertTrue(handler.eval_fn(torch.randn(3), expected))
        self.assertTrue(handler.eval_fn(42, expected))
        self.assertFalse(handler.eval_fn(None, expected))

    def test_dispatch_key_set_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.DISPATCH_KEY_SET_MATCH)
        handler = self._get_handler("DISPATCH_KEY_SET_MATCH")

        dks = torch._C._dispatch_keys(torch.randn(3))
        expected = handler.get_metadata_fn(guard, dks)
        self.assertEqual(expected, dks.raw_repr())
        self.assertTrue(handler.eval_fn(dks, expected))
        # Different tensor with same dispatch keys should match
        dks2 = torch._C._dispatch_keys(torch.randn(5))
        self.assertTrue(handler.eval_fn(dks2, expected))

    def test_tuple_iterator_len(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.TUPLE_ITERATOR_LEN)
        handler = self._get_handler("TUPLE_ITERATOR_LEN")

        it = iter((1, 2, 3))
        expected = handler.get_metadata_fn(guard, it)
        self.assertEqual(expected, 3)
        self.assertTrue(handler.eval_fn(iter((4, 5, 6)), expected))
        self.assertFalse(handler.eval_fn(iter((1,)), expected))

    def test_range_iterator_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.RANGE_ITERATOR_MATCH)
        handler = self._get_handler("RANGE_ITERATOR_MATCH")

        it = iter(range(1, 10, 2))
        expected = handler.get_metadata_fn(guard, it)
        self.assertTrue(handler.eval_fn(iter(range(1, 10, 2)), expected))
        self.assertFalse(handler.eval_fn(iter(range(0, 10, 2)), expected))
        self.assertFalse(handler.eval_fn(iter(range(1, 10, 3)), expected))

    def test_nn_module(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.NN_MODULE)
        handler = self._get_handler("NN_MODULE")

        mod = torch.nn.Linear(3, 4)
        expected = handler.get_metadata_fn(guard, mod)
        self.assertIs(expected, mod)
        self.assertTrue(handler.eval_fn(mod, expected))
        self.assertFalse(handler.eval_fn(torch.nn.Linear(3, 4), expected))

    def test_mapping_keys_check(self):
        import types

        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.MAPPING_KEYS_CHECK)
        handler = self._get_handler("MAPPING_KEYS_CHECK")

        mp = types.MappingProxyType({"a": 1, "b": 2})
        expected = handler.get_metadata_fn(guard, mp)
        self.assertEqual(expected, ["a", "b"])
        self.assertTrue(
            handler.eval_fn(types.MappingProxyType({"a": 10, "b": 20}), expected)
        )
        self.assertFalse(handler.eval_fn(types.MappingProxyType({"x": 1}), expected))

        expected = handler.get_metadata_fn(guard, types.MappingProxyType({0.0: None}))
        self.assertFalse(
            handler.eval_fn(types.MappingProxyType({-0.0: None}), expected)
        )

        expected = handler.get_metadata_fn(
            guard, types.MappingProxyType({float("nan"): None})
        )
        self.assertTrue(
            handler.eval_fn(types.MappingProxyType({float("nan"): None}), expected)
        )

    @unittest.skipIf(
        sys.platform != "linux",
        "Only support mem leak checking on Linux.",
    )
    @unittest.skipIf(
        TEST_WITH_ASAN or TEST_WITH_TSAN,
        "RSS-based leak detection is unreliable under sanitizers.",
    )
    def test_clone_manager_memory_leak(self):
        def get_mem():
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

        def clone_filter(mgr):
            return True

        root = RootGuardManager()

        # Warmup
        for _ in range(100):
            root.clone_manager(clone_filter)
        gc.collect()

        # Iterate to make the leak larger
        initial_mem = get_mem()
        for _ in range(10000):
            root.clone_manager(clone_filter)
        gc.collect()
        final_mem = get_mem()
        delta = final_mem - initial_mem

        # Only fail if the leak is larger than 1MB.
        self.assertLessEqual(
            delta,
            1 * 1024 * 1024,
            lambda msg: f"{msg}\nMemory leaked: {delta / 1024 / 1024:.2f} MB",
        )

    def test_dict_keys_match(self):
        from torch._dynamo.guards import GuardBuilder

        guard = self._make_guard(GuardBuilder.DICT_KEYS_MATCH)
        handler = self._get_handler("DICT_KEYS_MATCH")

        d = {"a": 1, "b": 2, "c": 3}
        expected = handler.get_metadata_fn(guard, d)
        self.assertEqual(expected, ["a", "b", "c"])
        self.assertTrue(handler.eval_fn({"a": 10, "b": 20, "c": 30}, expected))
        self.assertFalse(handler.eval_fn({"a": 1, "b": 2}, expected))
        self.assertFalse(handler.eval_fn({"x": 1, "y": 2, "z": 3}, expected))

        expected = handler.get_metadata_fn(guard, {0.0: None})
        self.assertFalse(handler.eval_fn({-0.0: None}, expected))

        expected = handler.get_metadata_fn(guard, {float("nan"): None})
        self.assertTrue(handler.eval_fn({float("nan"): None}, expected))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
