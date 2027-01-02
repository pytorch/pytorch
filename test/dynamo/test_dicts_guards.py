# Owner(s): ["module: dynamo"]

import enum
import operator
import unittest
from collections import defaultdict, namedtuple, OrderedDict
from functools import partial
from unittest.mock import patch

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch.nn
from torch._dynamo.source import LocalSource
from torch._dynamo.variables import dicts as dicts_variables
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    munge_exc,
    parametrize,
    subtest,
)
from torch.testing._internal.logging_utils import LoggingTestCase, make_logging_test


class DictGuardTests(LoggingTestCase):
    hw_classification = HardwareClassification.GENERIC

    thetype = dict

    @make_logging_test(recompiles=True)
    def test_popitem(self, records):
        d = self.thetype()
        d[1] = 2
        d[3] = 4

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            k, v = d.popitem()
            if k == 3 and v == 4:
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        y = fn(x)
        # sanity check
        self.assertEqual(len(records), 0)
        self.assertEqual(y, x.sin())

        d[3] = 5
        y = fn(x)
        self.assertEqual(len(records), 1)
        self.assertEqual(y, x.cos())
        record = self.getRecord(records, "d")
        self.assertIn(
            """d[3] == 4""",
            munge_exc(record),
        )

    @make_logging_test(recompiles=True)
    def test_cmp_eq(self, records):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d1, d2):
            if d1 == d2:
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        d1 = self.thetype({1: 2, 3: 4})
        d2 = self.thetype({1: 2, 5: 6})
        y = fn(x, d1, d2)
        # sanity check
        self.assertEqual(len(records), 0)
        self.assertEqual(y, x.cos())

        y = fn(x, d1, d1)
        self.assertEqual(len(records), 1)
        self.assertEqual(y, x.sin())
        record = self.getRecord(records, "d2")
        self.assertIn(
            "(HINT: Dictionary d2 must not contain key 3",
            munge_exc(record.getMessage()),
        )

    @make_logging_test(recompiles=True)
    def test_cmp_ne(self, records):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d1, d2):
            if d1 == d2:
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        d1 = self.thetype({1: 2, 3: 4})
        d2 = self.thetype({1: 2, 5: 6})
        y = fn(x, d1, d2)
        # sanity check
        self.assertEqual(len(records), 0)
        self.assertEqual(y, x.cos())

        y = fn(x, d1, d1)
        self.assertEqual(len(records), 1)
        self.assertEqual(y, x.sin())
        record = self.getRecord(records, "d2")
        self.assertIn(
            "(HINT: Dictionary d2 must not contain key 3",
            munge_exc(record.getMessage()),
        )

    @parametrize("present_during_tracing", [True, False])
    @parametrize("operation", ["dict", "keys", "items"])
    def test_contains_recompilation_message(self, present_during_tracing, operation):
        failures = []

        def fn(x, d):
            if operation == "items":
                contains = ("scale", 1) in d.items()
            elif operation == "keys":
                contains = "scale" in d.keys()  # noqa: SIM118
            else:
                contains = "scale" in d
            if contains:
                return x.sin()
            return x.cos()

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.tensor(1.0)
        initial_key = "scale" if present_during_tracing else "missing"
        changed_key = "missing" if present_during_tracing else "scale"
        initial = self.thetype({initial_key: 1, "other": 0})
        same_membership = self.thetype(initial, other=2)
        if operation == "dict":
            same_membership["added"] = 3
        changed = self.thetype({changed_key: 1, "other": 2})
        for mapping in (initial, same_membership):
            self.assertEqual(compiled_fn(x, mapping), fn(x, mapping))
        self.assertEqual(failures, [])
        self.assertEqual(compiled_fn(x, changed), fn(x, changed))

        self.assertEqual(len(failures), 1)
        negation = "" if present_during_tracing else "not "
        self.assertIn(
            f"{negation}___dict_contains('scale', d)",
            failures[0],
        )
        state = "present" if present_during_tracing else "absent"
        self.assertIn(
            f"(HINT: Dictionary d must {negation}contain key 'scale'; "
            f"Dynamo specialized the compiled code on this key being {state}.)",
            failures[0],
        )

    def test_items_contains_value_change(self):
        failures = []

        def fn(x, d):
            return x + (("scale", 1) in d.items())

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        for mapping in ({"scale": 1}, {"scale": 2}):
            mapping = self.thetype(mapping)
            self.assertEqual(compiled_fn(x, mapping), fn(x, mapping))
        self.assertEqual(len(failures), 1)
        self.assertIn("d['scale'] == 1", failures[0])
        self.assertNotIn("___dict_contains", failures[0])

    @parametrize("operation", ["dict", "get"])
    @parametrize("add_lookup_key", [False, True])
    def test_contains_object_key_recompilation_hint(self, operation, add_lookup_key):
        failures = []
        key = object()

        def fn(x, d):
            if operation == "get":
                return x + d.get(key, 2)
            return x + (key in d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        changed_key = key if add_lookup_key else "unrelated"
        for mapping in ({"kept": 1}, {"kept": 2}):
            mapping = self.thetype(mapping)
            self.assertEqual(compiled_fn(x, mapping), fn(x, mapping))
        self.assertEqual(failures, [])
        changed = self.thetype({"kept": 1, changed_key: 1})
        self.assertEqual(compiled_fn(x, changed), fn(x, changed))
        self.assertEqual(len(failures), 1)
        if operation == "get":
            self.assertIn(
                ".get(key, default)` traced the default for an absent key", failures[0]
            )
        self.assertIn("checks the complete key set", failures[0])
        self.assertIn(
            "its runtime source's value may differ from the current trace time value",
            failures[0],
        )
        self.assertIn(
            "unrelated key changes can also trigger recompilation", failures[0]
        )
        self.assertNotIn("None Dynamo", failures[0])

    @parametrize(
        "mapping_type, operation",
        [
            subtest((dict, "getitem"), name="dict_getitem"),
            subtest((dict, "contains"), name="dict_contains"),
            subtest((dict, "get"), name="dict_get"),
            subtest((dict, "get_no_default"), name="dict_get_no_default"),
            subtest((dict, "pop"), name="dict_pop"),
            subtest((dict, "pop_no_default"), name="dict_pop_no_default"),
            subtest((OrderedDict, "pop"), name="ordered_pop"),
            subtest((dict, "setdefault"), name="dict_setdefault"),
            subtest((dict, "setdefault_no_default"), name="dict_setdefault_no_default"),
            subtest((dict, "setitem"), name="dict_setitem"),
            subtest((OrderedDict, "setitem"), name="ordered_setitem"),
            subtest((dict, "delitem"), name="dict_delitem"),
            subtest((OrderedDict, "delitem"), name="ordered_delitem"),
            subtest((dict, "items"), name="dict_items"),
            subtest((defaultdict, "getitem"), name="defaultdict_getitem"),
        ],
    )
    def test_nan_key_recompilation_hint(self, mapping_type, operation):
        failures = []

        def fn(x, d, lookup_key):
            if operation == "contains":
                return x + (lookup_key in d)
            if operation == "items":
                return x + ((lookup_key, 3) in d.items())
            if operation == "setitem":
                d[lookup_key] = 5
                return x + 1
            try:
                if operation == "getitem":
                    value = d[lookup_key]
                elif operation == "get":
                    value = d.get(lookup_key, 5)
                elif operation == "get_no_default":
                    value = d.get(lookup_key)
                elif operation == "pop":
                    value = d.pop(lookup_key, 5)
                elif operation == "pop_no_default":
                    value = d.pop(lookup_key)
                elif operation == "setdefault":
                    value = d.setdefault(lookup_key, 5)
                elif operation == "setdefault_no_default":
                    value = d.setdefault(lookup_key)
                else:
                    del d[lookup_key]
                    value = 1
            except KeyError:
                value = -1
            return x + (value if value is not None else 0)

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        present, absent = float("nan"), float("nan")
        original = (
            defaultdict(lambda: 7) if mapping_type is defaultdict else mapping_type()
        )
        original[present] = 3
        x = torch.ones(1)
        for key in (present, absent):
            mapping, expected_mapping = original.copy(), original.copy()
            self.assertEqual(compiled_fn(x, mapping, key), fn(x, expected_mapping, key))
            self.assertEqual(list(mapping.items()), list(expected_mapping.items()))

        self.assertEqual(len(failures), 1)
        self.assertIn("___check_obj_id(lookup_key,", failures[0])
        self.assertIn(
            "requires a recompile: the NaN-containing key changed identity. "
            "Distinct NaN instances can hash differently because CPython uses "
            "object identity.",
            failures[0],
        )

    @parametrize("operation", ["getitem", "get", "get_default", "pop", "pop_default"])
    def test_missing_key_recompilation_hint(self, operation):
        failures = []

        def fn(x, d):
            try:
                if operation == "getitem":
                    value = d["scale"]
                elif operation == "get":
                    value = d.get("scale")
                elif operation == "get_default":
                    value = d.get("scale", 2)
                elif operation == "pop":
                    value = d.pop("scale")
                else:
                    value = d.pop("scale", 2)
            except KeyError:
                value = 1
            return x + (value if value is not None else 0)

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(1)
        for mapping in ({"kept": 1}, {"kept": 1, "scale": 3}):
            expected_mapping = mapping.copy()
            expected = fn(x, expected_mapping)
            self.assertEqual(compiled_fn(x, mapping), expected)
            self.assertEqual(mapping, expected_mapping)

        self.assertEqual(len(failures), 1)
        self.assertIn("not ___dict_contains('scale', d)", failures[0])
        if operation == "getitem":
            self.assertIn("[key]` traced KeyError for an absent key", failures[0])
        elif operation == "get":
            self.assertIn(".get(key)` traced None for an absent key", failures[0])
        elif operation == "get_default":
            self.assertIn(
                ".get(key, default)` traced the default for an absent key", failures[0]
            )
        elif operation == "pop":
            self.assertIn(
                ".pop(key)` traced KeyError without removing an entry", failures[0]
            )
        else:
            self.assertIn(
                ".pop(key, default)` traced the default without removing an entry",
                failures[0],
            )

    def test_missing_object_key_recompilation_hint(self):
        failures = []
        key = object()

        def fn(x, d):
            return x + d.get(key, 2)

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(1)
        self.assertEqual(compiled_fn(x, {"kept": 1}), x + 2)
        self.assertEqual(compiled_fn(x, {"kept": 1, key: 3}), x + 3)
        self.assertEqual(len(failures), 1)
        self.assertIn(
            ".get(key, default)` traced the default for an absent key", failures[0]
        )

    @parametrize("operation", ["kwdefaults", "length"])
    def test_complete_mapping_snapshot_recompile_hint(self, operation):
        failures = []

        def kwdefaults_fn(x, d):
            def inner(*, a=1):
                return a

            inner.__kwdefaults__ = d
            return x + inner()

        def length_fn(x, d):
            return x + len(d)

        fn = kwdefaults_fn if operation == "kwdefaults" else length_fn
        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        for mapping in ({"a": 2}, {"a": 2, "unused": 3}):
            expected = fn(x, mapping.copy())
            self.assertEqual(compiled_fn(x, mapping), expected)

        self.assertEqual(len(failures), 1)
        if operation == "kwdefaults":
            self.assertIn(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized the "
                "dictionary as a Python constant; a new key could otherwise be "
                "omitted from the constant or reconstructed dictionary.",
                failures[0],
            )
        else:
            self.assertIn(
                "`len(d)` was replaced with the entry count seen while tracing",
                failures[0],
            )

    def test_dict_update_recompile_hint(self):
        failures = []

        def fn(x, d, other):
            d.update(other)
            return x + 1, d

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1}, {"b": 2})
        compiled_fn(x, {"a": 1, "c": 3}, {"b": 2, "z": 4})

        self.assertIn("`d.update()` recorded its starting key set", failures[0])

    def test_dict_update_other_order_is_preserved(self):
        def fn(x, d, other):
            d.update(other)
            return x + 1, d

        compiled_fn = torch._dynamo.optimize("eager", nopython=True)(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1}, {"x": 2, "y": 3})
        result = compiled_fn(x, {"a": 1}, {"y": 3, "x": 2})

        expected_d = {"a": 1}
        expected = fn(x, expected_d, {"y": 3, "x": 2})
        self.assertEqual(list(result[1]), list(expected[1]))

    def test_dict_update_self_order_is_preserved_after_reconstruction(self):
        def fn(x, d, other):
            del d["gone"]
            d.update(other)
            return x + 1, d

        compiled_fn = torch._dynamo.optimize("eager", nopython=True)(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 2, "gone": 3}, {"x": 4, "y": 5})
        result = compiled_fn(x, {"b": 2, "a": 1, "gone": 3}, {"x": 4, "y": 5})

        expected_d = {"b": 2, "a": 1, "gone": 3}
        expected = fn(x, expected_d, {"x": 4, "y": 5})
        self.assertEqual(list(result[1]), list(expected[1]))

    def test_dict_setitem_recompile_hint(self):
        failures = []

        def fn(x, d):
            d["scale"] = 2
            return x + 1, d

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"kept": 1})
        compiled_fn(x, {"kept": 1, "unrelated": 3})

        self.assertIn("`d[key] = value` uses a complete key-set guard", failures[0])

    def test_dict_delitem_recompile_hint(self):
        failures = []

        def fn(x, d):
            del d["gone"]
            return x + 1, d

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "gone": 2})
        compiled_fn(x, {"a": 1, "b": 3, "gone": 2})

        self.assertIn(
            "`del d[key]` requires the complete starting key set", failures[0]
        )

    def test_ordered_dict_reduce_recompile_hint(self):
        failures = []

        def fn(x, d):
            result = d.__reduce_ex__(4)
            return x + 1, list(result[-1])

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, OrderedDict(a=1, b=2))
        compiled_fn(x, OrderedDict(b=2, a=1))

        self.assertIn(
            "`d.__reduce_ex__()` recorded the OrderedDict iterator", failures[0]
        )

    def test_flex_gemm_options_recompile_hint(self):
        from torch._higher_order_ops import flex_gemm

        failures = []

        def fn(x, other, d):
            return flex_gemm(torch.mm, (x, other), torch.relu, kernel_options=d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            dynamic=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = other = torch.ones(2, 2)
        compiled_fn(x, other, {"backend": "TRITON"})
        compiled_fn(x, other, {"backend": "TRITON", "config": {"tile_m": 64}})

        self.assertIn(
            "`d` (the FlexGEMM kernel_options mapping) became static", failures[0]
        )

    def test_set_disjoint_recompile_hint(self):
        failures = []

        def fn(x, d):
            return x + {"a"}.isdisjoint(d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"b": 2})
        compiled_fn(x, {"a": 1})

        self.assertIn("`d` supplied dictionary keys to `set.isdisjoint()`", failures[0])

    def test_constant_folded_constructor_recompile_hint(self):
        failures = []

        def fn(x, d):
            fields = enum.Enum("Fields", d)
            return x + (fields.b.name == "a")

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 1})
        compiled_fn(x, {"b": 1, "a": 1})

        self.assertIn(
            "Dynamo specialized on the result of the `Enum(...)` call evaluated "
            "with `d`",
            failures[0],
        )

    def test_complete_mapping_snapshot_hint_arguments(self):
        value = dicts_variables.ConstDictVariable({}, source=LocalSource("d"))
        hints = []

        def fake_install_guard(*guards, recompile_hint=None):
            hints.append(recompile_hint)

        with patch.object(dicts_variables, "install_guard", fake_install_guard):
            value.as_python_constant()
            value.keys_as_python_constant()
            value.clone()

        self.assertEqual(
            hints,
            [
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized the "
                "dictionary as a Python constant; a new key could otherwise be "
                "omitted from the constant or reconstructed dictionary.",
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized "
                "this dictionary's keys to select the entries handled by "
                "compiled code; a new key would be missed.",
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. An internal dict clone "
                "uses traced keys to build the cloned dict in a compiled call; "
                "new keys would be missed without this guard.",
            ],
        )

    @parametrize("mapping_type", [dict, OrderedDict])
    @parametrize("change", ["added", "removed"])
    def test_dict_copy_recompile_hint(self, mapping_type, change):
        failures = []

        def fn(x, d):
            return x + 1, d.copy()

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(1)
        initial = mapping_type({"a": 1, "kept": 2})
        changed = mapping_type(initial)
        if change == "added":
            changed["new"] = 3
        else:
            del changed["kept"]
        for mapping in (initial, changed):
            expected_mapping = mapping.copy()
            expected = fn(x, expected_mapping)
            self.assertEqual(compiled_fn(x, mapping), expected)
            self.assertEqual(mapping, expected_mapping)

        self.assertEqual(len(failures), 1)
        self.assertIn(
            "`d.copy()` requires the key-set check to exactly match as the dict "
            "is captured at trace time.",
            failures[0],
        )

    @parametrize("with_default", [False, True])
    def test_empty_dict_pop_recompile_hint(self, with_default):
        failures = []

        def fn(x, d):
            if with_default:
                value = d.pop("scale", 2)
            else:
                try:
                    value = d.pop("scale")
                except KeyError:
                    value = 1
            return x + value

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.ones(1)
        for mapping in ({}, {"scale": 3}):
            expected_mapping = mapping.copy()
            expected = fn(x, expected_mapping)
            self.assertEqual(compiled_fn(x, mapping), expected)
            self.assertEqual(mapping, expected_mapping)

        self.assertEqual(len(failures), 1)
        expected_result = "the default" if with_default else "KeyError"
        self.assertIn(
            f"`d.pop(key{', default' if with_default else ''})` traced "
            f"{expected_result} for an empty plain dictionary without hashing "
            "the key",
            failures[0],
        )

    def test_dict_order_recompile_hint(self):
        failures = []

        def fn(x, d):
            return x + 1, list(d.items())

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 2})
        compiled_fn(x, {"b": 2, "a": 1})

        self.assertIn(
            "if possible, write the operations for those keys explicitly, such "
            'as `fn(d["a"])` instead of iterating the dictionary.',
            failures[0],
        )

    def test_dict_repr_recompile_hint(self):
        failures = []

        def fn(x, d):
            return x + 1, repr(d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 2})
        compiled_fn(x, {"b": 2, "a": 1})

        self.assertIn(
            "If possible, format those keys explicitly instead of calling repr(d).",
            failures[0],
        )

    def test_pytree_mapping_recompile_hint(self):
        failures = []

        def fn(x, d):
            return x + 1, torch.utils._pytree.tree_map(lambda value: value + 1, d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 2})
        compiled_fn(x, {"b": 2, "a": 1})

        self.assertIn(
            "if possible, write the operations for those keys explicitly, such "
            'as `fn(d["a"])` instead of iterating the dictionary.',
            failures[0],
        )

    def test_kwargs_order_recompile_hint(self):
        failures = []

        def fn(x, d):
            def target(**kwargs):
                return x + (next(iter(kwargs)) == "a")

            return target(**d)

        compiled_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        x = torch.ones(1)
        compiled_fn(x, {"a": 1, "b": 2})
        compiled_fn(x, {"b": 2, "a": 1})

        self.assertIn(
            "If possible, pass the arguments explicitly, such as "
            '`target(x, a=d["a"])` instead of expanding `**d`',
            failures[0],
        )

    @make_logging_test(recompiles=True)
    def test_cmp_or(self, records):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d1, d2):
            d = d1 | d2
            if d.get(5, False):
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        d1 = self.thetype({1: 2, 3: 4})
        d2 = self.thetype({1: 2, 5: 6})
        y = fn(x, d1, d2)
        # sanity check
        self.assertEqual(len(records), 0)
        self.assertEqual(y, x.sin())

        y = fn(x, d1, d1)
        self.assertEqual(len(records), 1)
        self.assertEqual(y, x.cos())
        record = self.getRecord(records, "d2")
        self.assertIn(
            "`d2` was the incoming mapping for `dict.update()`",
            munge_exc(record.getMessage()),
        )

    @make_logging_test(recompiles=True)
    def test_cmp_ior(self, records):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d1, d2):
            d2 |= d1
            if d2.get(3, False):
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        d1 = self.thetype({1: 2, 3: 4})
        d2 = self.thetype({1: 2, 5: 6})
        d3, d4 = d2.copy(), d2.copy()
        y = fn(x, d1, d2)
        # sanity check
        self.assertEqual(len(records), 0)
        self.assertEqual(y, x.sin())

        y = fn(x, d3, d4)
        self.assertEqual(len(records), 1)
        self.assertEqual(y, x.cos())
        record = self.getRecord(records, "d1")
        self.assertIn(
            "`d1` was the incoming mapping for `d2.update()`",
            munge_exc(record.getMessage()),
        )


class DictRecompileTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    def test_dictionary_length_guard_bypasses_subclass_override(self, mapping_type):
        class Mapping(mapping_type):
            def __len__(self):
                return 99

        def fn(x, mapping):
            return x + sum(mapping.values()), len(mapping), tuple(mapping)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for _ in range(2):
            mapping = (
                Mapping(None, a=2) if mapping_type is defaultdict else Mapping(a=2)
            )
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("mapping_type", [dict, OrderedDict])
    @parametrize("operation", ["repr", "reversed", "enum"])
    def test_dict_materialization_order_guard(self, mapping_type, operation):
        def fn(x, mapping):
            if operation == "repr":
                return x + 1, repr(mapping)
            if operation == "reversed":
                return x + 1, list(reversed(mapping))
            return x + 1, enum.Enum("Fields", mapping).b.name

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for keys in ("abc", "acb"):
            mapping = mapping_type(
                (key, 1 if operation == "enum" else ord(key)) for key in keys
            )
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
            if mapping_type is OrderedDict:
                mapping.move_to_end("a")
            else:
                mapping["a"] = mapping.pop("a")
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 4)

    def test_constructed_dict_key_guard(self):
        def fn(x, key):
            mapping = {key: 7}
            return x + mapping.get("a", 0)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for key in ("b", "a"):
            self.assertEqual(compiled(x, key), fn(x, key))

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    def test_empty_dict_membership_reuses_graph(self, mapping_type):
        def fn(x, key, mapping):
            if key in mapping:
                return x + mapping[key]
            return x.cos()

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        mapping = mapping_type()
        self.assertEqual(compiled(x, 1, mapping), fn(x, 1, mapping))
        mapping[2] = 5
        self.assertEqual(compiled(x, 1, mapping), fn(x, 1, mapping))
        self.assertEqual(counter.frame_count, 1)
        mapping[1] = 3
        self.assertEqual(compiled(x, 1, mapping), fn(x, 1, mapping))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("key", ["a", 3, (1, 2)])
    @parametrize("items_view", [False, True])
    def test_input_dict_contains_key_guard(self, key, items_view):
        def fn(x, mapping, key):
            if items_view:
                return x + ((key, 1) in mapping.items())
            return x + (key in mapping)

        x = torch.zeros(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for mapping in ({key: 1}, {"other": 1}, {key: 2}):
            self.assertEqual(compiled(x, mapping, key), fn(x, mapping, key))

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("operation", ["contains", "get", "pop", "setitem", "delitem"])
    @parametrize(
        "make_key",
        [
            subtest(lambda: float("nan"), name="float"),
            subtest(lambda: complex(float("nan"), 0), name="complex_real"),
            subtest(lambda: complex(0, float("nan")), name="complex_imag"),
            subtest(lambda: (float("nan"),), name="tuple"),
            subtest(lambda: (0, (float("nan"),)), name="nested_tuple"),
        ],
    )
    def test_input_dict_nan_key_guard(self, mapping_type, operation, make_key):
        def fn(x, mapping, key):
            if operation == "contains":
                return x + (key in mapping)
            if operation == "setitem":
                mapping[key] = 2
                return x + 1
            if operation == "delitem":
                try:
                    del mapping[key]
                except KeyError:
                    return x - 1
                return x + 1
            return x + getattr(mapping, operation)(key, 0)

        absent, present = make_key(), make_key()
        mapping = mapping_type()
        mapping[present] = 1
        x = torch.zeros(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for key in (present, absent, present, absent):
            expected_mapping, actual_mapping = mapping.copy(), mapping.copy()
            self.assertEqual(
                compiled(x, actual_mapping, key), fn(x, expected_mapping, key)
            )
            self.assertEqual(
                list(actual_mapping.items()), list(expected_mapping.items())
            )

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    def test_empty_dict_iteration_identity_guard(self, mapping_type):
        def fn(x, mapping):
            return x + 1, id(mapping), tuple(mapping)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        mappings = [mapping_type(), mapping_type()]
        for mapping in mappings:
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 2)

    @torch._dynamo.config.patch(use_recursive_dict_tags_for_guards=True)
    def test_empty_module_dict_recursive_tags(self):
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cache = {}

            def forward(self, x):
                for value in self.cache.values():
                    x = x + value
                return x.sin()

        module = Module()
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(module, backend=counter, fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(compiled(x), module(x))
        module.cache["key"] = 2
        self.assertEqual(compiled(x), module(x))
        self.assertEqual(counter.frame_count, 2)

    def test_dict_contains(self):
        sd = dict()
        sd[2] = 5
        sd[4] = 10

        def fn(x):
            if 1 in sd:
                x = x * 2
            else:
                x = x * 3
            return x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

        # Ensure a recompilation
        sd[1] = 15
        self.assertEqual(fn(x), opt_fn(x))

        # Ensure not recompilation because the traced program remains same here.
        sd[2] = 10
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            self.assertEqual(fn(x), opt_fn(x))

    def test_dict_guard_on_keys_order(self):
        d = {
            2: 4,
            3: 5,
        }

        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x, d):
            for key, value in d.items():
                x = x * key + value
            return x

        opt_fn = torch.compile(fn, backend=cnts)
        opt_fn(torch.randn(4), d)
        opt_fn(torch.randn(4), d)
        # No recompilation
        self.assertEqual(cnts.frame_count, 1)

        # move 2 to the end
        d[2] = d.pop(2)

        x = torch.randn(4)
        res = opt_fn(x, d)
        # Check recompilation
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(res, fn(x, d))

    @parametrize(
        "cls",
        [
            subtest(dict, name="dict"),
            subtest(OrderedDict, name="OrderedDict"),
            subtest(partial(defaultdict, int), name="defaultdict"),
        ],
    )
    @parametrize(
        "truth_fn",
        [
            subtest(lambda d: not d, name="not"),
            subtest(bool, name="bool"),
            subtest(operator.not_, name="operator_not"),
            subtest(operator.truth, name="operator_truth"),
        ],
    )
    @parametrize("empty_first", [True, False])
    def test_dict_truthiness_guards_emptiness(self, cls, truth_fn, empty_first):
        def fn(x, d):
            t = truth_fn(d)
            return x + (1 if t else 0)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.zeros(1)
        inputs = [cls(), cls(a=1)]
        if not empty_first:
            inputs.reverse()
        for d in inputs:
            self.assertEqual(opt_fn(x, d), fn(x, d))
        self.assertEqual(cnts.frame_count, 2)

    def test_empty_dict_constant_fold_guards_keys(self):
        def fn(x, d):
            return x + len(operator.or_(d, {"b": 2}))

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.zeros(1)
        for d in ({}, {"a": 1}):
            self.assertEqual(opt_fn(x, d), fn(x, d))
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_guard_on_keys_order2(self):
        d = {
            2: 4,
            3: 5,
        }

        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x, d):
            for key in d:
                value = d[key]
                x = x * key + value
            return x

        opt_fn = torch.compile(fn, backend=cnts)
        opt_fn(torch.randn(4), d)
        opt_fn(torch.randn(4), d)
        # No recompilation
        self.assertEqual(cnts.frame_count, 1)

        # move 2 to the end
        d[2] = d.pop(2)

        x = torch.randn(4)
        res = opt_fn(x, d)
        # Check recompilation
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(res, fn(x, d))

    def test_lazy_key_guarding(self):
        d = {"a": 2, "b": 3, "c": 5}

        def fn(x):
            return x * d["a"]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

        # Since key c was not used, it should not lead to a recompilation
        d.pop("c")
        d["d"] = 10

        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            ref = fn(x)
            res = opt_fn(x)
            self.assertEqual(ref, res)

    def test_lazy_key_non_const_guarding(self):
        d = {
            list: 2,
            dict: 3,
            OrderedDict: 5,
            namedtuple: 7,
        }

        def fn(x):
            return x * d[list]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

        # The unused key can change without recompilation.
        d.pop(dict)
        d[defaultdict] = 10

        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            ref = fn(x)
            res = opt_fn(x)
            self.assertEqual(ref, res)

    def test_dict_order_keys(self):
        def fn(d):
            c = 0
            for v in d.values():
                c += v
            return c

        args1 = {}
        args1["a"] = torch.rand(10)
        args1["b"] = torch.rand(10)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(args1), opt_fn(args1))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

        # A different order of keys recompiles
        args2 = {}
        args2["b"] = args1["b"]
        args2["a"] = args1["a"]
        self.assertEqual(fn(args2), opt_fn(args2))
        self.assertEqual(cnts.frame_count, 2)
        # Extra calls don't recompile
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_namedtuple(self):
        def fn(d):
            if namedtuple in d:
                return d[3] * 2
            else:
                return d[3] * 3

        args1 = {namedtuple: None, 3: torch.randn(3)}
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(fn(args1), opt_fn(args1))
        self.assertEqual(cnts.frame_count, 1)
        # Test a failing namedtuple guard
        args2 = {2: None, 3: torch.randn(3)}
        self.assertEqual(fn(args2), opt_fn(args2))
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_order_keys_tensors(self):
        def fn(d, x):
            return d[x] + 3

        args1 = {}
        x = torch.randn(10)
        y = torch.randn(10)
        z = torch.randn(10)
        args1[x] = y
        args1[3] = z

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(fn(args1, x), opt_fn(args1, x))
        self.assertEqual(cnts.frame_count, 1)

        # Calling again doesn't recompile (same id and key order)
        opt_fn(args1, x)
        self.assertEqual(cnts.frame_count, 1)
        args2 = {}
        args2[3] = z
        args2[x] = y

        # Different order recompiles
        self.assertEqual(fn(args2, x), opt_fn(args2, x))
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_order_keys_modules(self):
        def fn(d, x):
            return d[x](torch.ones(2, 2))

        args1 = {}
        x = torch.nn.Linear(2, 2)
        y = torch.nn.Linear(2, 2)
        z = torch.nn.Linear(2, 2)
        args1[x] = y
        args1[3] = z

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(args1, x), opt_fn(args1, x))
        self.assertEqual(cnts.frame_count, 1)

        # Calling again doesn't recompile (same id and key order)
        opt_fn(args1, x)
        self.assertEqual(cnts.frame_count, 1)
        args2 = {}
        args2[3] = z
        args2[x] = y

        # Different order recompiles
        self.assertEqual(fn(args2, x), opt_fn(args2, x))
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_tag_guard(self):
        class Foo:
            def __init__(self) -> None:
                self.scalar = 10

        def fn(d, x):
            return d["a"] * d["b"] * d["c"].scalar * x

        foo = Foo()

        d = {"a": 2, "b": 3, "c": foo}

        opt_fn = torch.compile(fn, backend="eager")
        inp = torch.randn(3, 3)
        self.assertEqual(fn(d, inp), opt_fn(d, inp))

        d["a"] = 4
        self.assertEqual(fn(d, inp), opt_fn(d, inp))

        # Check that recompilation happens
        foo.scalar = 12
        self.assertEqual(fn(d, inp), opt_fn(d, inp))

    def test_empty_dict_recompilation(self):
        def fn(d, x):
            if d:
                return torch.cos(x)
            return torch.sin(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn({}, x), opt_fn({}, x))
        self.assertEqual(fn({"a": 1}, x), opt_fn({"a": 1}, x))

    def test_getitem_keyerror_guard_recompiles(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/201369
        # d[key] raising KeyError inside a try/except must still guard on
        # whether `key` is present, just like d.get(key) and `key in d` do.
        # Otherwise the compiled graph is reused once the key appears, and
        # the function silently returns the stale except-branch result.
        def fn(d, t):
            try:
                v = d["x"]
            except KeyError:
                return t - 1
            return v.sum()

        t = torch.tensor(0.0)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)

        d = {}
        self.assertEqual(opt_fn(d, t), fn(d, t))
        self.assertEqual(cnt.frame_count, 1)

        d = {"x": torch.ones(3)}
        self.assertEqual(opt_fn(d, t), fn(d, t))
        self.assertEqual(cnt.frame_count, 2)


instantiate_parametrized_tests(DictGuardTests)


instantiate_parametrized_tests(DictRecompileTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
