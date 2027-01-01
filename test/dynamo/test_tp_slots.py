# Owner(s): ["module: dynamo"]

"""Tests for CPython type slot detection in Dynamo.

Tests that get_type_slots correctly identifies which protocol methods
(sequence, mapping, number, type) are implemented by various types.
"""

import collections
import collections.abc
import dataclasses
import enum

import torch
from torch._C._dynamo import (
    get_type_slots,
    has_slot,
    PyMappingSlots,
    PyNumberSlots,
    PySequenceSlots,
    PyTypeSlots,
)
from torch._dynamo.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class TestTypeSlots(TestCase):
    """Test suite for type slot detection."""

    hw_classification = HardwareClassification.GENERIC

    def _get_slot_info(self, obj_type):
        """Helper to get and unpack slot information."""
        seq_slots, map_slots, num_slots, type_slots = get_type_slots(obj_type)
        return seq_slots, map_slots, num_slots, type_slots

    def test_dict_slots(self):
        """Test that dict has mapping protocol but not sequence protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(dict)

        # dict should NOT have sq_length (sequence protocol)
        self.assertFalse(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))

        # dict SHOULD have mapping protocol
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_LENGTH))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_SUBSCRIPT))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_ASS_SUBSCRIPT))

    def test_list_slots(self):
        """Test that list has sequence protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(list)

        # list SHOULD have sequence protocol
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

        # list also has mapping protocol for compatibility (mp_length, mp_subscript, mp_ass_subscript)
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_LENGTH))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_SUBSCRIPT))

    def test_tuple_slots(self):
        """Test that tuple has sequence protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(tuple)

        # tuple SHOULD have sequence protocol
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

    def test_set_slots(self):
        """Test that set has sequence protocol for contains."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(set)

        # set SHOULD have sq_contains
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

        # set should NOT have mapping protocol
        self.assertFalse(has_slot(map_slots, PyMappingSlots.MP_LENGTH))

    def test_dict_subclass_slots(self):
        """Test that dict subclasses have both mapping and sequence protocol."""

        class DictSubclass(dict):
            pass

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(DictSubclass)

        # Dict subclasses expose both protocols for compatibility
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_LENGTH))

    def test_list_subclass_slots(self):
        """Test that list subclasses have sequence protocol."""

        class ListSubclass(list):
            pass

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(ListSubclass)

        # List subclasses should have sequence protocol
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))

    def test_int_slots(self):
        """Test that int has number protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(int)

        # int SHOULD have number protocol operations
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_ADD))
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_SUBTRACT))
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_MULTIPLY))

    def test_str_slots(self):
        """Test that str has sequence protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(str)

        # str SHOULD have sequence protocol
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

    def test_type_has_call_slot(self):
        """Test that type objects have tp_call slot."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(type)

        # type SHOULD have tp_call (for calling classes/types)
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_CALL))

    def test_type_has_hash_slot(self):
        """Test that most types have tp_hash slot."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(int)

        # int SHOULD have tp_hash
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_HASH))

    def test_custom_class_slots(self):
        """Test that custom user-defined classes have minimal slots."""

        class CustomClass:
            pass

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(CustomClass)

        # Custom classes should not have sequence/mapping/number protocol by default
        self.assertFalse(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertFalse(has_slot(map_slots, PyMappingSlots.MP_LENGTH))

    def test_set_subclass_slots(self):
        """Test that set subclasses inherit set protocol."""

        class SetSubclass(set):
            pass

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(SetSubclass)

        # Set subclasses should have sq_contains
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

    def test_tuple_subclass_slots(self):
        """Test that tuple subclasses inherit sequence protocol."""

        class TupleSubclass(tuple):
            __slots__ = ()

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(TupleSubclass)

        # Tuple subclasses should have sequence protocol
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))

    def test_mutable_mapping_slots(self):
        """Test that MutableMapping ABC has mapping protocol."""

        class MyMapping(collections.abc.MutableMapping):
            def __init__(self):
                self._data = {}

            def __getitem__(self, key):
                return self._data[key]

            def __setitem__(self, key, value):
                self._data[key] = value

            def __delitem__(self, key):
                del self._data[key]

            def __iter__(self):
                return iter(self._data)

            def __len__(self):
                return len(self._data)

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(MyMapping)

        # MutableMapping subclasses should have mapping protocol
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_LENGTH))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_SUBSCRIPT))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_ASS_SUBSCRIPT))

    def test_frozen_dataclass_slots(self):
        """Test that frozen dataclasses have standard object slots."""

        @dataclasses.dataclass(frozen=True)
        class FrozenData:
            x: int
            y: str

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(FrozenData)

        # Frozen dataclasses should have basic type slots like hash
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_HASH))

    def test_enum_slots(self):
        """Test that Enum types have expected slots."""

        class Color(enum.Enum):
            RED = 1
            GREEN = 2
            BLUE = 3

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(Color)

        # Enums should have type protocol slots
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_HASH))

    def test_enum_member_slots(self):
        """Test that individual enum members work correctly."""

        class Status(enum.Enum):
            PENDING = "pending"
            ACTIVE = "active"

        # Enum members are instances, test the enum class
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(Status)
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_HASH))

    def test_metaclass_slots(self):
        """Test that metaclass types have tp_call for instantiation."""

        class MyMeta(type):
            pass

        class MyClass(metaclass=MyMeta):
            pass

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(MyMeta)

        # Metaclasses should have tp_call for creating instances
        self.assertTrue(has_slot(type_slots, PyTypeSlots.TP_CALL))

    def test_dict_subclass_with_custom_len(self):
        """Test dict subclass with custom __len__ (the original bug case)."""

        class DictWithCustomLen(dict):
            def __len__(self):
                return super().__len__() - 1

        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(
            DictWithCustomLen
        )

        # Should have both protocols (CPython compatibility)
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_LENGTH))
        self.assertTrue(has_slot(map_slots, PyMappingSlots.MP_LENGTH))

    def test_frozenset_slots(self):
        """Test that frozenset has sequence protocol for contains."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(frozenset)

        # frozenset SHOULD have sq_contains
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_CONTAINS))

    def test_float_slots(self):
        """Test that float has number protocol."""
        seq_slots, map_slots, num_slots, type_slots = self._get_slot_info(float)

        # float SHOULD have number protocol operations
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_ADD))
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_SUBTRACT))
        self.assertTrue(has_slot(num_slots, PyNumberSlots.NB_MULTIPLY))

    def test_deque_sq_item_only(self):
        """deque has sq_item but NOT mp_subscript — generic_getitem dispatches to Branch 2."""
        seq_slots, map_slots, _, _ = self._get_slot_info(collections.deque)
        self.assertFalse(has_slot(map_slots, PyMappingSlots.MP_SUBSCRIPT))
        self.assertTrue(has_slot(seq_slots, PySequenceSlots.SQ_ITEM))

    def test_nb_index_int_bool(self):
        """int and bool have nb_index (pass _PyIndex_Check)."""
        for t in [int, bool]:
            _, _, num_slots, _ = self._get_slot_info(t)
            self.assertTrue(
                has_slot(num_slots, PyNumberSlots.NB_INDEX),
                lambda msg: f"{msg}\n{t.__name__} should have nb_index",
            )

    def test_nb_index_absent(self):
        """float, str, complex do NOT have nb_index (fail _PyIndex_Check)."""
        for t in [float, str, complex]:
            _, _, num_slots, _ = self._get_slot_info(t)
            self.assertFalse(
                has_slot(num_slots, PyNumberSlots.NB_INDEX),
                lambda msg: f"{msg}\n{t.__name__} should NOT have nb_index",
            )

    def test_mp_subscript_on_subscriptable_types(self):
        """All types with mp_subscript_impl overrides must have the C-level slot."""
        import torch

        for t in [
            list,
            tuple,
            dict,
            str,
            bytes,
            range,
            collections.OrderedDict,
            collections.defaultdict,
            torch.Tensor,
            torch.Size,
        ]:
            _, map_slots, _, _ = self._get_slot_info(t)
            self.assertTrue(
                has_slot(map_slots, PyMappingSlots.MP_SUBSCRIPT),
                lambda msg: f"{msg}\n{t.__name__} should have mp_subscript",
            )


class _Plain:
    pass


_KEYWORD_CALLS = {
    "unary": lambda: [1, 2].__len__(extra=1),
    "binary": lambda: (3).__add__(4, extra=1),
    "indexarg": lambda: [1].__mul__(2, extra=1),
    "objobjproc": lambda: (1,).__contains__(1, extra=1),
    "richcmp": lambda: _Plain().__eq__(_Plain(), extra=1),
    "setattr": lambda: _Plain().__setattr__("a", 2, extra=1),
}

_ATTRIBUTE_NAME_CALLS = {
    "setattr": lambda: _Plain().__setattr__(1, 2),
    "delattr": lambda: _Plain().__delattr__(1),
}


class TestSlotWrapperArguments(TestCase):
    """Argument checks of the wrappers in Dynamo's slotdefs table."""

    hw_classification = HardwareClassification.GENERIC

    def _compiled_type_error(self, call):
        def fn(x):
            try:
                call()
            except TypeError as e:
                return x + 1, str(e)
            return x - 1, ""

        return torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    @parametrize("case", list(_KEYWORD_CALLS))
    def test_rejects_keywords(self, case):
        out, msg = self._compiled_type_error(_KEYWORD_CALLS[case])
        self.assertEqual(out, torch.full((1,), 2.0))
        # Dynamo words it differently from CPython's "wrapper __len__() takes ...".
        self.assertIn("takes no keyword arguments", msg)

    @parametrize("case", list(_ATTRIBUTE_NAME_CALLS))
    def test_attribute_name_must_be_string(self, case):
        call = _ATTRIBUTE_NAME_CALLS[case]
        with self.assertRaises(TypeError) as eager:
            call()
        out, msg = self._compiled_type_error(call)
        self.assertEqual(out, torch.full((1,), 2.0))
        self.assertEqual(msg, str(eager.exception))


instantiate_parametrized_tests(TestSlotWrapperArguments)


if __name__ == "__main__":
    run_tests()
