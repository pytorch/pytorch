# Owner(s): ["module: dynamo"]

import collections
import copyreg
import enum
import io
import math
import os
import pickle
import types
import typing
from unittest import mock

import torch
import torch._inductor.test_case
from torch._dynamo.exc import PackageError
from torch._dynamo.guards import (
    _Missing,
    GuardsStatePickler,
    is_portable_identity_guard,
    pickle_guards_state,
)
from torch._dynamo.package import load_guards_state
from torch._dynamo.utils import get_type_dict_no_user_code, get_type_mro_no_user_code
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class _Perm(enum.Flag):
    R = 1
    W = 2


_RAW_DESCRIPTORS = [
    os.DirEntry.is_file,
    list.count,
    dict.__dict__["fromkeys"],
]
_generic_class_getitem = typing.Generic.__dict__["__class_getitem__"]
if isinstance(_generic_class_getitem, types.ClassMethodDescriptorType):
    _RAW_DESCRIPTORS.append(_generic_class_getitem)


class _ODictSubclass(collections.OrderedDict):
    __slots__ = ("slot",)

    def __setattr__(self, name, value):
        if name == "__dict__":
            raise AssertionError("State restoration must bypass __setattr__")
        super().__setattr__(name, value)


class _NormalizingODict(collections.OrderedDict):
    def __setitem__(self, key, value):
        super().__setitem__(key.lower() if isinstance(key, str) else key, value)


class _ODictGetState(collections.OrderedDict):
    def __init__(self):
        super().__init__(constructor=0)
        self.__dict__ = _DictState(recreated="constructor", saved=0)

    def __getstate__(self):
        return {"saved": self.saved} if self.saved is not None else None


class _ODictTupleState(tuple):
    __slots__ = ()

    def __len__(self):
        raise AssertionError("State inspection must bypass tuple overrides")

    def __getitem__(self, index):
        raise AssertionError("State inspection must bypass tuple overrides")


class _ODictCustomState(_ODictGetState):
    def __getstate__(self):
        return self.saved


class _ODictSetState(_ODictGetState):
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.state_restored = tuple(self)
        self.move_to_end("b")


class _ODictMeta(type):
    def __call__(cls):
        result = super().__call__()
        result["constructor"] = 0
        result.recreated, result.saved = "constructor", 0
        return result


class _ODictWithMeta(collections.OrderedDict, metaclass=_ODictMeta):
    __getstate__ = _ODictGetState.__getstate__


class _DictState(dict):
    def __setitem__(self, key, value):
        super().__setitem__(key, value * 2 if isinstance(value, int) else value)

    def setdefault(self, *args):
        raise AssertionError("State restoration must bypass dictionary overrides")


class _ODictStateHooks(collections.OrderedDict):
    def __getstate__(self):
        return self.saved

    def __setstate__(self, state):
        self.saved = state
        self.state_restored = (tuple(dict.keys(self)), tuple(self))


class _ODictSlotsState(_ODictSubclass):
    def __getstate__(self):
        return {"saved": self.saved}, {"slot": self.slot}


@instantiate_parametrized_tests
class TestGuardsStatePickler(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    class NestedOrderedDict(collections.OrderedDict):
        pass

    def _roundtrip_ordered_dict(self, value, *tracked):
        buf = io.BytesIO()
        objects = {id(obj): obj for obj in tracked}
        GuardsStatePickler(objects, {}, {}, {}, buf).dump(value)
        return load_guards_state(buf.getvalue())

    @parametrize(
        "state",
        [
            None,
            0,
            "",
            (),
            {},
            {"saved": 3},
            ({}, {}),
            ({"saved": 3}, {}),
            _ODictTupleState(({"saved": 3}, {})),
        ],
    )
    def test_ordered_dict_custom_state_matches_pickle(self, state):
        mapping = _ODictCustomState()
        mapping.saved = state
        try:
            expected = pickle.loads(pickle.dumps(mapping))
        except pickle.UnpicklingError as error:
            with self.assertRaisesRegex(type(error), str(error)):
                self._roundtrip_ordered_dict(mapping, mapping)
            return
        loaded, saved = self._roundtrip_ordered_dict((mapping, state), mapping, state)
        self.assertEqual(vars(loaded), vars(expected))
        if isinstance(state, _ODictTupleState):
            self.assertIs(type(saved), _ODictTupleState)
            self.assertEqual(tuple(iter(saved)), tuple(iter(state)))
        else:
            self.assertEqual(saved, state)
        if type(state) is dict:
            self.assertIsNot(vars(loaded), saved)

    @parametrize("mapping_type", [collections.OrderedDict, _ODictCustomState])
    def test_ordered_dict_instance_state_preserves_alias(self, mapping_type):
        mapping = mapping_type()
        if mapping_type is _ODictCustomState:
            mapping.__dict__ = _DictState()
            mapping.saved = vars(mapping)
        loaded, attrs = self._roundtrip_ordered_dict((mapping, vars(mapping)), mapping)
        self.assertIs(vars(loaded), attrs)

    def test_ordered_dict_unlinked_storage_uses_native_pickle(self):
        mapping = collections.OrderedDict(a=1)
        dict.__setitem__(mapping, "unlinked", 2)
        expected = pickle.loads(pickle.dumps(mapping))
        self.assertEqual(self._roundtrip_ordered_dict(mapping), expected)

    @parametrize("local", [False, True])
    def test_ordered_dict_requires_global_class(self, local):
        class LocalOrderedDict(collections.OrderedDict):
            pass

        mapping_type = LocalOrderedDict if local else self.NestedOrderedDict
        mapping = mapping_type(a=1)
        with self.assertRaisesRegex(
            PackageError, "Please define the class at global scope"
        ):
            self._roundtrip_ordered_dict(mapping, mapping)

    @parametrize(
        "mapping_type",
        [collections.OrderedDict, _ODictSubclass, _ODictStateHooks, _ODictSlotsState],
    )
    @parametrize("nan_key", [False, True])
    def test_ordered_dict_storage_order_and_aliases(self, mapping_type, nan_key):
        shared = []
        key = float("nan") if nan_key else "A"
        mapping = mapping_type()
        collections.OrderedDict.__setitem__(mapping, key, shared)
        mapping["b"] = shared
        mapping.saved = mapping.slot = shared
        mapping["self"] = mapping
        mapping.alias = mapping
        mapping.move_to_end(key)
        loaded, attrs = self._roundtrip_ordered_dict((mapping, vars(mapping)), mapping)
        self.assertIs(type(loaded), mapping_type)
        loaded_key = list(loaded)[-1]
        if nan_key:
            self.assertTrue(math.isnan(loaded_key))
        else:
            self.assertEqual(loaded_key, "A")
        raw_order, linked_order = [loaded_key, "b", "self"], ["b", "self", loaded_key]
        self.assertEqual(list(loaded), linked_order)
        self.assertEqual(list(dict.keys(loaded)), raw_order)
        self.assertIs(loaded.saved, loaded[loaded_key])
        self.assertIs(loaded.saved, loaded["b"])
        self.assertIs(loaded["self"], loaded)
        if mapping_type is _ODictStateHooks:
            self.assertEqual(
                loaded.state_restored, (tuple(raw_order), tuple(linked_order))
            )
        else:
            self.assertIs(loaded.slot, loaded.saved)
        if mapping_type in (collections.OrderedDict, _ODictSubclass):
            self.assertIs(loaded.alias, loaded)
            self.assertIs(loaded.__dict__, attrs)

    @parametrize("mapping_type", [_ODictGetState, _ODictSetState, _ODictWithMeta])
    @parametrize("saved", [None, 3])
    def test_ordered_dict_state_hooks(self, mapping_type, saved):
        mapping = mapping_type()
        mapping.clear()
        mapping.update(a=1, b=2)
        mapping.saved = saved
        mapping.recreated = "overwritten"
        expected = pickle.loads(pickle.dumps(mapping))
        loaded = self._roundtrip_ordered_dict(mapping, mapping)
        self.assertEqual(list(loaded), list(expected))
        self.assertEqual(list(dict.keys(loaded)), list(dict.keys(expected)))
        self.assertEqual(vars(loaded), vars(expected))
        self.assertEqual(loaded.recreated, "constructor")

    @parametrize(
        "mapping_type",
        [_ODictGetState, _NormalizingODict, _ODictWithMeta],
    )
    @parametrize("tracked", [False, True])
    def test_reordered_ordered_dict_overrides(self, mapping_type, tracked):
        mapping = mapping_type()
        mapping.clear()
        mapping.update(a=1, b=2)
        mapping.move_to_end("a")
        if tracked:
            with self.assertRaisesRegex(
                PackageError, "Cannot preserve OrderedDict storage order"
            ):
                self._roundtrip_ordered_dict(mapping, mapping)
        else:
            expected = pickle.loads(pickle.dumps(mapping))
            loaded = self._roundtrip_ordered_dict(mapping)
            self.assertIs(type(loaded), mapping_type)
            self.assertEqual(list(loaded.items()), list(expected.items()))
            self.assertEqual(vars(loaded), vars(expected))

    @parametrize("reducer", ["registered", "__reduce__", "__reduce_ex__"])
    def test_ordered_dict_registered_reducer(self, reducer):
        mapping = _ODictSubclass(a=1)
        if reducer != "registered":
            setattr(mapping, reducer, lambda *args: (dict, ()))
        with mock.patch.dict(
            copyreg.dispatch_table,
            {_ODictSubclass: lambda value: (dict, ())}
            if reducer == "registered"
            else {},
        ):
            loaded = self._roundtrip_ordered_dict(mapping, mapping)
        self.assertIs(type(loaded), dict)
        self.assertEqual(loaded, {})

    # Pickler-level: these drive GuardsStatePickler, or the loader it feeds,
    # directly rather than through a capture, so none of
    # TestGuardSerialization's setup applies.

    @parametrize("descriptor", _RAW_DESCRIPTORS)
    def test_raw_descriptors_require_an_immutable_owner(self, descriptor):
        owner = descriptor.__objclass__
        flags = type.__dict__["__flags__"].__get__(owner, type(owner))
        if not flags & (1 << 8):  # Py_TPFLAGS_IMMUTABLETYPE
            with self.assertRaisesRegex(PackageError, "mutable owner"):
                GuardsStatePickler(
                    {id(descriptor): descriptor}, {}, {}, {}, io.BytesIO()
                ).dump(descriptor)
            return
        buf = io.BytesIO()
        GuardsStatePickler({id(descriptor): descriptor}, {}, {}, {}, buf).dump(
            descriptor
        )
        self.assertIs(load_guards_state(buf.getvalue()), descriptor)

    def test_type_dict_helpers_bypass_metaclass_hooks(self):
        calls = []
        marker = object()

        class Meta(type):
            def __getattribute__(cls, name):
                calls.append(name)
                raise AssertionError(f"unexpected metaclass lookup: {name}")

        class D(metaclass=Meta):
            value = marker

        self.assertIs(get_type_dict_no_user_code(D)["value"], marker)
        mro = get_type_mro_no_user_code(D)
        self.assertEqual(len(mro), 2)
        self.assertIs(mro[0], D)
        self.assertIs(mro[1], object)
        self.assertIs(GuardsStatePickler._unpickle_type_dict_item(D, "value"), marker)
        self.assertEqual(calls, [])

    def test_module_bookkeeping_containers_are_never_registered_as_pruned(self):
        # nn.Module.__getattr__ indexes _parameters/_buffers/_modules for every
        # attribute outside __dict__, so a loaded module whose bookkeeping had
        # been pruned raised TypeError on every parameter access.
        m = torch.nn.Linear(2, 2)
        pickler = GuardsStatePickler({id(m): m}, {}, {}, {}, io.BytesIO())
        pickler.dump({"m": m})
        for name in (
            "_parameters",
            "_buffers",
            "_modules",
            "_non_persistent_buffers_set",
        ):
            self.assertNotIn(id(m.__dict__[name]), pickler.missing_values, name)
        self.assertIn(id(m.__dict__["_forward_hooks"]), pickler.missing_values)

    def test_module_with_its_own_setstate_is_not_pruned(self):
        # RNNBase.__setstate__ indexes self._all_weights, an unguarded exact
        # list; a module whose __setstate__ is not nn.Module's is pickled whole.
        lstm = torch.nn.LSTM(4, 4)
        pickler = GuardsStatePickler({id(lstm): lstm}, {}, {}, {}, io.BytesIO())
        pickler.dump({"m": lstm})
        for name in ("_all_weights", "_flat_weights_names", "_flat_weights"):
            self.assertNotIn(id(lstm.__dict__[name]), pickler.missing_values, name)

    def test_a_composite_flag_member_without_a_name(self):
        # On Python 3.10 a composite Flag member's name is None.
        member = _Perm.R | _Perm.W
        buf = io.BytesIO()
        with mock.patch.object(member, "_name_", None):
            self.assertFalse(is_portable_identity_guard("ID_MATCH", (), member))
            GuardsStatePickler({}, {}, {}, {}, buf).dump({"perms": member})
        self.assertIs(load_guards_state(buf.getvalue())["perms"], member)

    def test_literal_on_a_fake_tensor_owned_name_is_not_a_guard_read(self):
        from torch._subclasses.fake_tensor import maybe_get_fake_constant

        x = torch.randn(3)
        x._is_param = True
        x.constant = 2
        # Unrelated guards on the same interned values.
        tree = {id(v): v for v in (x, True, 2)}
        buf = io.BytesIO()
        GuardsStatePickler(tree, {}, {}, {}, buf).dump({"x": x})
        out = load_guards_state(buf.getvalue())["x"]
        self.assertIs(out._is_param, True)
        self.assertIsNone(maybe_get_fake_constant(out))

    def test_fake_tensor_setter_names_are_owned(self):
        from torch._subclasses.fake_tensor import (
            maybe_get_fake_device,
            maybe_get_item_memo,
        )

        x = torch.randn(3)
        x.fake_device = torch.device("meta")
        x.item_memo = [5]
        buf = io.BytesIO()
        GuardsStatePickler({id(x): x}, {}, {}, {}, buf).dump({"x": x})
        out = load_guards_state(buf.getvalue())["x"]
        self.assertEqual(maybe_get_fake_device(out), torch.device("cpu"))
        self.assertIsNone(maybe_get_item_memo(out))
        tree = {id(v): v for v in (x, x.item_memo)}
        with self.assertRaisesRegex(PackageError, "reads 'item_memo' off a tensor"):
            GuardsStatePickler(tree, {}, {}, {}, io.BytesIO()).dump({"x": x})

    def test_tensor_attributes_carried_through_the_pickle(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        x = torch.randn(3)
        x.me = x
        x._cpu_copy = torch.randn(2)
        x.gen = (i for i in range(3))
        x._dynamo_dynamic_indices = {0}
        x._dynamo_weak_dynamic_indices = {1}
        fake = FakeTensorMode().from_tensor(torch.randn(3))
        fake.scale = 2
        tree = {
            id(v): v for v in (x, x._cpu_copy, x._dynamo_weak_dynamic_indices, fake)
        }
        buf = io.BytesIO()
        GuardsStatePickler(tree, {}, {}, {}, buf).dump({"x": x, "fake": fake})
        state = load_guards_state(buf.getvalue())
        out = state["x"]
        self.assertIs(out.me, out)
        self.assertEqual(out._cpu_copy.shape, (2,))
        # The generator does not pickle; its name survives for a HASATTR guard.
        self.assertIsInstance(out.gen, _Missing)
        # An unregistered marking is dropped, not left as a _Missing.
        self.assertFalse(hasattr(out, "_dynamo_dynamic_indices"))
        self.assertEqual(out._dynamo_weak_dynamic_indices, {1})
        self.assertEqual(state["fake"].scale, 2)
        self.assertNotIn(b"FakeTensorMode", buf.getvalue())

    def test_symbolic_scalars_are_refused_as_package_errors(self):
        # SymInt was refused with a RuntimeError while SymFloat and SymBool fell
        # through to default pickling; all three are the same serialization
        # limit and surface as the PackageError the bypass path understands.
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        for sym in (
            env.create_unbacked_symint(),
            env.create_unbacked_symfloat(),
            env.create_unbacked_symbool(),
        ):
            with self.assertRaisesRegex(
                PackageError, f"Cannot serialize {type(sym).__name__} "
            ):
                GuardsStatePickler({id(sym): sym}, {}, {}, {}, io.BytesIO()).dump(
                    {"s": sym}
                )
        # An unguarded symbolic LOCAL is a bystander: pickle_guards_state
        # registers it and it is pruned before the refusal is reached.
        s, x = env.create_unbacked_symint(), torch.randn(2)
        graph = types.SimpleNamespace(
            guards=[],
            local_scope={"s": s, "x": x},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={id(x): x}, value_guarded_containers={}
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertIsInstance(out.output_graph.local_scope["s"], _Missing)

    def test_a_guarded_dynamic_fake_is_refused_not_loaded_broken(self):
        # The sizes of a guarded dynamic-shaped fake's meta template are
        # symbolic and in no guard tree: empty_like keeps the fake's symbolic
        # sizes, so the template's size() tuple carries SymInts. Pruning them
        # would dump a payload that dies at load in empty_strided, so the
        # refusal must stay unconditional.
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        mode = FakeTensorMode(shape_env=ShapeEnv())
        ctx = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.DYNAMIC]
        )
        fake = mode.from_tensor(torch.randn(4, 3), symbolic_context=ctx)
        with self.assertRaisesRegex(PackageError, "Cannot serialize SymInt"):
            GuardsStatePickler({id(fake): fake}, {}, {}, {}, io.BytesIO()).dump(
                {"t": fake}
            )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
