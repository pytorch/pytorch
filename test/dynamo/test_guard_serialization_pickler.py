# Owner(s): ["module: dynamo"]

import builtins
import collections
import copyreg
import enum
import functools
import io
import math
import os
import pickle
import sys
import threading
import types
import typing
import unittest
import weakref
from typing import Any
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
from torch._dynamo.package import _PRUNED_VALUE_PID, load_guards_state
from torch._dynamo.utils import (
    CleanupHook,
    get_type_dict_no_user_code,
    get_type_mro_no_user_code,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


def global_func(x):
    return x + 1


class _Perm(enum.Flag):
    R = 1
    W = 2


class UnpicklableDefault:
    def __reduce__(self):
        raise RuntimeError("unrelated default cannot pickle")


def _cell_is_empty(cell):
    try:
        cell.cell_contents
    except ValueError:
        return True
    return False


def global_add(obj, x):
    return x + 1


class Inputs:
    def __init__(self, x, unused):
        self.x = x
        self.unused = unused


class SlottedByName:
    # A slot named for the function it will hold: a method bound under that name
    # has a class-level member descriptor but no instance __dict__ to inspect.
    __slots__ = ("global_add",)


class StaticHolder:
    # getattr(self, "global_add") returns the raw function, not a bound method.
    global_add = staticmethod(global_add)


class GetattrProxy:
    # __getattr__ dynamically serves the bound function's name; probing
    # getattr(self, name) to check resolution would run user code (and recurse).
    probed: list[str] = []

    def __getattr__(self, name):
        GetattrProxy.probed.append(name)
        if name == "global_add":
            return global_add
        raise AttributeError(name)


class RaisingProbes:
    # Any attribute probe of the instance raises something other than
    # AttributeError; the reducer must not read the instance outside its try.
    def __getattribute__(self, name):
        raise RuntimeError(f"probed {name}")


class RaisingNameProxy:
    # A callable whose __name__ lookup raises something other than
    # AttributeError, as a proxy might. Records what was asked for, so a test
    # can pin that the reducer never asks at all.
    probed: list[str] = []

    def __getattr__(self, name):
        RaisingNameProxy.probed.append(name)
        if name == "__name__":
            raise RuntimeError("proxy has no __name__")
        raise AttributeError(name)

    def __call__(self, obj, x):
        return x


def _shared_cell_wrappers():
    shared = torch.zeros(2)

    @functools.wraps(global_func)
    def a(x):
        return shared

    @functools.wraps(global_func)
    def b(x):
        return shared

    return a, b


# wraps gives both global_func's qualname (no "<locals>"), so they are
# fqn-mismatched and rebuilt by value only when a guard registers them.
SHARED_CELL_WRAPPED_A, SHARED_CELL_WRAPPED_B = _shared_cell_wrappers()


class PlainMethods:
    def add(self, x):
        return x

    @classmethod
    def make(cls):
        return cls()


if torch.distributed.is_available():

    class _PyBackend(torch._C._distributed_c10d.Backend):
        # A Python backend, as torch/distributed/_nccl4py/backend.py defines one.
        # Module-level: a <locals> class would hit the local-scope refusal that
        # sits behind the unsupported-types branch even without this change.
        def __init__(self):
            super().__init__(0, 1)
            self.calls = []


class _ModuleWithGenerators(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.its = [(i for i in range(3))]
        self.opts = {"k": (i for i in range(3))}
        self.tagset = {(i for i in range(3))}
        self.blob = bytearray(b"x")
        self.empty = ()
        self.cfg = {"a": 1}


def _make_sum_callback():
    def cb(x):
        return x.sum((0, 1))

    return cb


_Cfg = collections.namedtuple("_Cfg", "opts")


class _ModuleSharingAConstantTuple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cb = _make_sum_callback()
        # The compiler folds equal constant tuples in one module into ONE object,
        # so this unguarded attribute IS cb's `(0, 1)` code constant.
        self.dims = (0, 1)


class _ModuleWithDtypeAttr(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dt = torch.float32
        self.dev = torch.device("cpu")
        self.dots = ...
        self.empty = ()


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

    def test_loader_turns_the_pruned_persistent_id_into_the_missing_sentinel(self):
        # Every occurrence loads as ONE shared _Missing: the sentinel carries
        # nothing but its reason, so distinct pruned values need not stay distinct.
        class Pruning(pickle.Pickler):
            def persistent_id(self, obj):
                return _PRUNED_VALUE_PID if isinstance(obj, bytearray) else None

        buf = io.BytesIO()
        Pruning(buf).dump([bytearray(b"a"), bytearray(b"b"), 1])
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out[0], _Missing)
        self.assertIs(out[0], out[1])
        self.assertEqual(out[2], 1)

    def test_prunes_an_unguarded_builtin_container_holding_a_generator(self):
        # The C pickler saves an exact list/dict/tuple by type and never consults
        # reducer_override, so registering one in missing_values still left
        # "cannot pickle 'generator' object". persistent_id sees every object.
        m = _ModuleWithGenerators()
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m, id(m.cfg): m.cfg}, {}, {}, {}, buf).dump(
            {"m": m, "shared": ()}
        )
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["m"].its, _Missing)
        self.assertIs(out["m"].its, out["m"].opts)
        self.assertIsInstance(out["m"].tagset, _Missing)
        self.assertIsInstance(out["m"].blob, _Missing)
        self.assertEqual(out["m"].cfg, {"a": 1})
        self.assertEqual(out["m"].empty, ())
        self.assertEqual(out["shared"], ())

    def test_a_verbatim_default_element_survives_an_unguarded_alias(self):
        # A value-guarded __defaults__ tuple travels whole, element by element.
        # When an element is also an UNGUARDED module attribute, the module,
        # pickled first, registers it mid-dump; persistent_id must still leave
        # the verbatim tuple's element real, or EQUALS_MATCH misses forever.
        m = _ModuleWithGenerators()

        def fn(a, cfg=[1, m.cfg]):  # noqa: B006
            return a

        graph = types.SimpleNamespace(
            guards=[],
            local_scope={"m": m, "fn": fn},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={
                id(m): m,
                id(fn): fn,
                id(fn.__defaults__): fn.__defaults__,
            },
            value_guarded_containers={id(fn.__defaults__): fn.__defaults__},
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertEqual(
            out.output_graph.local_scope["fn"].__defaults__, ([1, {"a": 1}],)
        )
        # The protection is by object, so the module's alias stays real too.
        self.assertEqual(out.output_graph.local_scope["m"].cfg, {"a": 1})

    def test_a_verbatim_default_inside_a_namedtuple_survives_an_unguarded_alias(self):
        # A tuple SUBCLASS inside a value-guarded __defaults__ must not stop the
        # verbatim walk: the aliased dict below it would otherwise be substituted
        # and EQUALS_MATCH, which falls back to == for a namedtuple, would miss.
        m = _ModuleWithGenerators()

        def fn(a, cfg=_Cfg(m.cfg)):
            return a

        graph = types.SimpleNamespace(
            guards=[],
            local_scope={"m": m, "fn": fn},
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={
                id(m): m,
                id(fn): fn,
                id(fn.__defaults__): fn.__defaults__,
            },
            value_guarded_containers={id(fn.__defaults__): fn.__defaults__},
        )
        out = load_guards_state(
            pickle_guards_state(types.SimpleNamespace(output_graph=graph), builder)
        )
        self.assertEqual(
            out.output_graph.local_scope["fn"].__defaults__, (_Cfg({"a": 1}),)
        )

    def test_an_unguarded_tuple_shared_with_a_code_constant_is_not_substituted(self):
        # A guarded <locals> callback is rebuilt by value, co_consts included; an
        # unguarded tuple attribute that is the same object must not turn that
        # constant into the sentinel, so tuples stay on the C fast path.
        m = _ModuleSharingAConstantTuple()
        self.assertIs(m.dims, m.cb.__code__.co_consts[1])
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m, id(m.cb): m.cb}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertEqual(out.cb.__code__.co_consts[1], (0, 1))
        self.assertEqual(out.cb(torch.ones(2, 3)), torch.tensor(6.0))
        self.assertEqual(out.dims, (0, 1))

    def test_loader_rejects_a_foreign_persistent_id(self):
        class Foreign(pickle.Pickler):
            def persistent_id(self, obj):
                return "foo" if obj == "X" else None

        buf = io.BytesIO()
        Foreign(buf).dump(["X"])
        with self.assertRaisesRegex(
            pickle.UnpicklingError, "unknown guards state persistent id 'foo'"
        ):
            load_guards_state(buf.getvalue())

    def test_an_unguarded_interned_singleton_is_not_pruned(self):
        # Pruning is keyed by id(): an unguarded module attribute holding
        # torch.float32 registered the one dtype object as missing, and every
        # tensor pickled after it then carried the sentinel as its dtype.
        m = _ModuleWithDtypeAttr()
        t = torch.randn(2)
        buf = io.BytesIO()
        state = {"m": m, "t": t, "dots": ..., "empty": ()}
        GuardsStatePickler({id(m): m, id(t): t}, {}, {}, {}, buf).dump(state)
        out = load_guards_state(buf.getvalue())
        self.assertIs(out["m"].dt, torch.float32)
        self.assertEqual(out["m"].dev, torch.device("cpu"))
        self.assertEqual(out["t"].dtype, torch.float32)
        # Ellipsis (a code constant of every `x[...]`) and () are shared too.
        self.assertIs(out["dots"], ...)
        self.assertEqual(out["empty"], ())

    def test_a_non_literal_subclass_instance_is_still_pruned(self):
        # The skip is by exact type: an IntEnum member is an int but not a
        # shared literal, so an unguarded one still prunes to the sentinel.
        class Color(enum.IntEnum):
            RED = 1

        m = _ModuleWithDtypeAttr()
        m.color = Color.RED
        buf = io.BytesIO()
        GuardsStatePickler({id(m): m}, {}, {}, {}, buf).dump({"m": m})
        self.assertIsInstance(load_guards_state(buf.getvalue())["m"].color, _Missing)

    def test_an_unguarded_interned_singleton_local_is_not_pruned(self):
        # The other registration site: pickle_guards_state marks every
        # unguarded local-scope leaf as missing, so a bare dtype local poisoned
        # the tensors' dtype the same way.
        # A class is shared the same way: torch.Tensor is the pytype of every
        # tensor payload, and the leaf loop has no callable filter. A <locals>
        # class cannot be pickled by name, so it stays pruned.
        class Local:
            pass

        t = torch.randn(2)
        graph = types.SimpleNamespace(
            guards=[],
            local_scope={
                "dt": torch.float32,
                "cfg": {"cls": torch.Tensor, "local": Local},
                "t": t,
            },
            global_scope={},
            guard_on_key_order=set(),
        )
        builder = types.SimpleNamespace(
            guard_tree_values={id(t): t}, value_guarded_containers={}
        )
        state = types.SimpleNamespace(output_graph=graph)
        out = load_guards_state(pickle_guards_state(state, builder)).output_graph
        self.assertIs(out.local_scope["dt"], torch.float32)
        self.assertIs(out.local_scope["cfg"]["cls"], torch.Tensor)
        self.assertIsInstance(out.local_scope["cfg"]["local"], _Missing)
        self.assertEqual(out.local_scope["t"].dtype, torch.float32)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    def test_unsupported_types_prune_unless_a_guard_reads_them(self):
        # A c10d Backend is not a ProcessGroup, so an unguarded one failed the
        # dump instead of pruning to the sentinel; a Python subclass of the C++
        # Backend (the backend extension point) cannot be pickled either. A
        # GUARDED unsupported value (a TYPE_MATCH on a stream local, a
        # FAKE_SCRIPT_TYPE_MATCH on a process-group local) must not prune, or
        # the rebuilt guard compares against the sentinel forever: it
        # is refused by name, and pickle_guards_state re-raises that
        # PackageError unchanged as the bypass reason.
        from torch._C._distributed_c10d import Backend, ProcessGroup
        from torch.distributed._backends.fake import FakeProcessGroup

        pg = FakeProcessGroup._create_internal(0, world_size=2)
        self.assertIsInstance(pg, Backend)
        self.assertNotIsInstance(pg, ProcessGroup)
        referent = _ModuleWithDtypeAttr()
        objs = (
            pg,
            Backend(0, 1),
            _PyBackend(),
            ProcessGroup(0, 1),
            torch.Stream(device="cpu"),
        )
        for obj in (*objs, weakref.ref(referent)):
            with self.subTest(type(obj).__name__):
                buf = io.BytesIO()
                GuardsStatePickler({}, {}, {}, {}, buf).dump({"o": obj})
                self.assertIsInstance(load_guards_state(buf.getvalue())["o"], _Missing)
                graph = types.SimpleNamespace(
                    guards=[],
                    local_scope={"o": obj},
                    global_scope={},
                    guard_on_key_order=set(),
                )
                builder = types.SimpleNamespace(
                    guard_tree_values={id(obj): obj}, value_guarded_containers={}
                )
                with self.assertRaisesRegex(
                    PackageError,
                    f"^a guard reads a {type(obj).__name__}, which cannot be",
                ):
                    pickle_guards_state(
                        types.SimpleNamespace(output_graph=graph), builder
                    )

    def test_reduce_keeps_the_function_dict_key_set(self):
        # __dict__ must round-trip with its key set intact: an unguarded value
        # prunes to _Missing IN PLACE, exactly like the sibling containers
        # (__defaults__/__kwdefaults__/__annotations__). Dropping the key
        # instead shrinks the dict, so a guard reading its shape rebakes against
        # the smaller dict at load and never matches again. See the attributes
        # branch in _reduce_function_by_value.
        def base(x):
            return x

        base.tag = 2.0  # guarded
        base.cache = threading.Lock()  # unpicklable and unguarded
        buf = io.BytesIO()
        gtv = {id(base): base, id(base.tag): base.tag}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(set(out.__dict__), {"tag", "cache"})
        self.assertEqual(out.__dict__["tag"], 2.0)
        self.assertIsInstance(out.__dict__["cache"], _Missing)

    def test_a_whole_tuple_guard_keeps_defaults_verbatim(self):
        # An EQUALS_MATCH on the __defaults__ tuple rebakes its constant from the
        # rebuilt function at load, so the tuple comes back whole even though an
        # unguarded sibling sits beside a guarded element (a call-site default
        # binding next to `f.__defaults__ == (...)` is ordinary code).
        def base(x, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        d = base.__defaults__
        gtv = {id(base): base, id(d): d, id(d[1]): d[1]}
        buf = io.BytesIO()
        pickler = GuardsStatePickler(gtv, {}, {}, {id(d): d}, buf)
        pickler.dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], Inputs)
        self.assertIsInstance(out.__defaults__[1], Inputs)

    def test_a_recorded_tuple_is_kept_verbatim_without_a_tree_entry(self):
        # The recording alone decides a plain tuple. An EQUALS_MATCH registers
        # the value it reads, so a recorded tuple is in guard_tree_values too;
        # omitting it here is what tells the rule from the older two-step one,
        # whose prune of a guarded tuple would be a silent forever-miss.
        def base(x, a=Inputs(1, 2)):
            return x

        d = base.__defaults__
        buf = io.BytesIO()
        GuardsStatePickler({id(base): base}, {}, {}, {id(d): d}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], Inputs)

    def test_a_length_guarded_tuple_is_pruned_per_value(self):
        # A tuple registered without a value guard (what bind_args installs on
        # __defaults__ for any called function with a positional default) is
        # pruned per value: its unguarded elements are dropped, the guarded one
        # and the length survive.
        def base(x, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        d = base.__defaults__
        gtv = {id(base): base, id(d): d, id(d[1]): d[1]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__defaults__[1], Inputs)

    def test_a_container_subclass_stays_verbatim(self):
        # A dict/tuple subclass is carried whole whenever it is kept: its type
        # must survive for the guard reading the slot, so its values are not
        # pruned either.
        def base(x, *, a=Inputs(1, 2), b=Inputs(3, 4)):
            return x

        base.__kwdefaults__ = collections.OrderedDict(base.__kwdefaults__)
        kw = base.__kwdefaults__
        gtv = {id(base): base, id(kw): kw, id(kw["b"]): kw["b"]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(type(out.__kwdefaults__), collections.OrderedDict)
        self.assertIsInstance(out.__kwdefaults__["a"], Inputs)

    def test_pruned_shared_closure_cell_stays_shared(self):
        # An unguarded shared cell prunes to a single _Missing cell, and the two
        # functions closing over it must still share that one pruned cell;
        # _prune_cell memoizes by the original cell's id. Rebuilding a fresh
        # pruned cell per function would silently unshare them. See _prune_cell.
        def outer():
            shared = UnpicklableDefault()

            def a():
                return shared

            def b():
                return shared

            return a, b

        a, b = outer()
        self.assertIs(a.__closure__[0], b.__closure__[0])
        buf = io.BytesIO()
        # Only the functions are rooted; the shared cell and its contents are
        # omitted from guard_tree_values, so the cell is pruned.
        gtv = {id(a): a, id(b): b}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["a"].__closure__[0].cell_contents, _Missing)
        self.assertIs(out["a"].__closure__[0], out["b"].__closure__[0])

    def test_locals_function_prunes_unguarded_values(self):
        # A <locals> function is rebuilt by value too, and used to carry its
        # defaults and closure verbatim: one unpicklable unguarded neighbour
        # bypassed the whole package. Pruning has to keep the signature's
        # shape -- defaults length, kwdefaults keys -- so a guard reading the
        # structure rather than the values still rebuilds against it.
        def outer():
            captured = UnpicklableDefault()

            def inner(x, unused=UnpicklableDefault(), *, kw=UnpicklableDefault()):
                return x, captured

            return inner

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__kwdefaults__["kw"], _Missing)
        self.assertIsInstance(out.__closure__[0].cell_contents, _Missing)

    @unittest.skipIf(sys.version_info < (3, 12), "PEP 695 generic functions")
    def test_reduce_prunes_unguarded_type_params(self):
        # A generic function's __type_params__ holds TypeVars that do not pickle
        # (pickle resolves them by name as typing.T and refuses), and
        # functools.wraps copies __type_params__ onto every wrapper of a
        # generic, so an unguarded one is pruned rather than failing the dump.
        ns: dict[str, Any] = {}
        exec("def gen[T](x: T):\n    return x\n", ns)
        gen = ns["gen"]
        buf = io.BytesIO()
        GuardsStatePickler({id(gen): gen}, {}, {}, {}, buf).dump({"fn": gen})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(len(out.__type_params__), 1)
        self.assertIsInstance(out.__type_params__[0], _Missing)

    def test_a_raising_annotation_read_drops_the_set_but_not_a_recursion_error(self):
        # The reducer's policy for a read that raises, which on 3.14 is the
        # FORWARDREF read hitting an annotation that does real work outside a
        # name lookup (the rule is in _reduce_function_by_value). The read
        # itself is dead code below 3.14 and only one CI job runs a 3.14 shard,
        # so patch the read: an expression that raises drops the set, since the
        # prune makes the slot optional, while a RecursionError is the dump's
        # own limit, which pickle_guards_state reports as a bypass, so it must
        # not become an empty set. The real read is exercised by the 3.14-only
        # test below.
        def fn(x: int) -> int:
            return x

        exc: Exception = TypeError("Cannot stringify annotation")

        def raising_read(obj, *, evaluate=False):
            raise exc

        read = staticmethod(raising_read)
        with mock.patch.object(GuardsStatePickler, "_read_raw_annotations", read):
            buf = io.BytesIO()
            with self.assertLogs("torch._dynamo.guards", level="DEBUG") as logs:
                GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
            log_lines = logs.output
            self.assertTrue(
                any("dropping the annotations" in line for line in log_lines)
            )
            exc = RecursionError("maximum recursion depth exceeded")
            with self.assertRaisesRegex(RecursionError, "maximum recursion depth"):
                GuardsStatePickler({id(fn): fn}, {}, {}, {}, io.BytesIO()).dump(fn)
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__annotations__, {})
        self.assertEqual(out(3), 3)

    @unittest.skipIf(sys.version_info < (3, 14), "PEP 649 lazy annotations are 3.14+")
    def test_reduce_prunes_an_unresolvable_annotation_and_drops_a_raising_one(self):
        # On 3.14 reading __annotations__ evaluates them lazily and raises
        # NameError for a name that is not defined at read time (one written for
        # TYPE_CHECKING, say); the FORWARDREF read hands back a proxy instead,
        # which is unguarded and pruned, so the dump neither raises nor fails on
        # the proxy. An annotation that formats a proxy in an f-string raises
        # (the proxy refuses __format__); that is caught and drops the set.
        ns = {"__name__": __name__}
        exec(
            "def outer():\n"
            "    def inner(x: OnlyUnderTypeChecking, y: int) -> int:\n"
            "        return y\n"
            "    def odd(x: f'{Missing}'):\n"
            "        return x\n"
            "    return inner, odd\n",
            ns,
        )
        inner, odd = ns["outer"]()
        # Pin the fixture: every unguarded annotation prunes to _Missing, so the
        # assertion below reads the same whether x came back a proxy or resolved.
        with self.assertRaisesRegex(NameError, "OnlyUnderTypeChecking"):
            inner.__annotations__
        buf = io.BytesIO()
        GuardsStatePickler({id(inner): inner, id(odd): odd}, {}, {}, {}, buf).dump(
            {"inner": inner, "odd": odd}
        )
        out = load_guards_state(buf.getvalue())
        self.assertIsInstance(out["inner"].__annotations__["x"], _Missing)
        self.assertEqual(out["inner"](1, 2), 2)
        self.assertEqual(out["odd"].__annotations__, {})

    def test_reduce_restores_a_manually_set_type_params(self):
        # __type_params__ can be assigned on any version. Below 3.12 it lives in
        # __dict__, so the carried __dict__ and the reducer's type_params both
        # hold it and the assignment order in _apply_function_state decides which
        # wins; on 3.12+ it is a slot and must not leak into __dict__.
        def fn(x):
            return x

        fn.__type_params__ = (int,)
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(int): int}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__type_params__, (int,))
        if sys.version_info >= (3, 12):
            self.assertNotIn("__type_params__", out.__dict__)

    def test_reduce_prunes_in_place_beside_a_kept_default(self):
        # A kept element beside pruned siblings stays at its index/key, so a
        # guard on a default's VALUE reads the right slot after reload.
        def base(
            x,
            a=UnpicklableDefault(),
            b=Inputs(1, 2),
            *,
            c=UnpicklableDefault(),
            d=Inputs(3, 4),
        ):
            return x

        d, kw = base.__defaults__, base.__kwdefaults__
        gtv = {id(base): base, id(d[1]): d[1], id(kw["d"]): kw["d"]}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": base})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__defaults__[0], _Missing)
        self.assertIsInstance(out.__defaults__[1], Inputs)
        self.assertIsInstance(out.__kwdefaults__["c"], _Missing)
        self.assertIsInstance(out.__kwdefaults__["d"], Inputs)

    def test_reduce_sentinels_an_unpicklable_annotation(self):
        # An annotation nothing guards can be an unpicklable local class; it must
        # be pruned to a sentinel rather than fail the whole dump (which silently
        # bypasses the package). Pruning is selective: an annotation some guard
        # reads is carried through verbatim, only the unguarded one sentinels.
        class Local:
            pass

        def fn(x, y):
            return x

        fn.__annotations__ = {"x": Local, "y": int}
        buf = io.BytesIO()
        GuardsStatePickler({id(int): int}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__annotations__["x"], _Missing)
        self.assertIs(out.__annotations__["y"], int)

    def test_reduce_sentinels_an_unpicklable_doc(self):
        # __doc__ prunes like an annotation: a doc no guard reads can be an
        # unpicklable object (here a lock reassigned onto __doc__), so it must
        # sentinel rather than fail the whole dump. A guarded doc is carried
        # through verbatim -- see test_guard_rooted_at_wrapper_preserves_copied_doc.
        def fn(x):
            return x

        fn.__doc__ = threading.Lock()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIsInstance(out.__doc__, _Missing)

    def test_reduce_dict_keys_type(self):
        dict_keys = type({}.keys())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"t": dict_keys})
        self.assertIs(load_guards_state(buf.getvalue())["t"], dict_keys)

    def test_rebuilt_functions_keep_a_shared_closure_cell_shared(self):
        # Two fqn-mismatched functions (wraps wrappers, so the guard_tree_values
        # gate is what carries them; a <locals> pair never consults it) closing
        # over one variable must still share the cell after reload; rebuilding
        # every cell silently unshares them.
        a, b = SHARED_CELL_WRAPPED_A, SHARED_CELL_WRAPPED_B
        self.assertIs(a.__closure__[0], b.__closure__[0])
        buf = io.BytesIO()
        cell = a.__closure__[0]
        gtv = {id(a): a, id(b): b, id(cell.cell_contents): cell.cell_contents}
        pickler = GuardsStatePickler(gtv, {}, {}, {}, buf)
        pickler.dump({"a": a, "b": b})
        out = load_guards_state(buf.getvalue())
        self.assertIs(out["a"].__closure__[0], out["b"].__closure__[0])
        # The gate carried the cell's contents rather than pruning them.
        self.assertNotIsInstance(out["a"].__closure__[0].cell_contents, _Missing)

    def test_rebuilt_locals_function_keeps_its_name(self):
        # The old <locals> rebuild passed __qualname__ where FunctionType wants
        # __name__, so a reloaded local function reported "outer.<locals>.f" as
        # its __name__.
        def outer():
            def f(x):
                return x

            return f

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual((out.__name__, out.__qualname__), ("f", fn.__qualname__))

    def test_rebuilt_wrapper_is_scoped_to_the_module_that_compiled_it(self):
        # functools.wraps copies __module__ from the wrappee, but the wrapper's
        # body reads the decorator module's globals. A rebuild that imported
        # __module__ handed it the wrappee's dict; the compile scope travels
        # separately so the rebuilt function's __globals__ is the decorator's.
        deco_mod = types.ModuleType("_guard_deco_mod_for_scope_test")
        deco_mod.SCALE = 100
        exec(
            "import functools\n"
            "def deco(f):\n"
            "    @functools.wraps(f)\n"
            "    def wrapper(x):\n"
            "        return f(x) * SCALE\n"
            "    return wrapper\n",
            deco_mod.__dict__,
        )
        sys.modules[deco_mod.__name__] = deco_mod
        self.addCleanup(sys.modules.pop, deco_mod.__name__, None)
        fn = deco_mod.deco(global_func)
        self.assertEqual(fn.__module__, __name__)
        buf = io.BytesIO()
        # global_func is registered so the closure cell holding it is kept and
        # the rebuilt wrapper can be CALLED (the guard pickler never does).
        gtv = {id(fn): fn, id(global_func): global_func}
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(out.__globals__, deco_mod.__dict__)
        self.assertEqual(out.__module__, __name__)
        # SCALE resolves through the decorator module; __module__'s dict has none.
        self.assertEqual(out(1), (1 + 1) * 100)

    def test_reduce_restores_a_non_str_module(self):
        # Dynamo cannot trace a function whose __module__ is not a str (its
        # trace rules split it), so this is pickler-level: a decorator can still
        # leave one behind, and the reducer must neither TypeError on
        # `__module__ in sys.modules` (an unhashable value would) nor drop the
        # value it restores.
        fn = types.FunctionType(global_func.__code__, globals(), "global_func")
        fn.__module__ = ["not", "a", "module"]
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertEqual(out.__module__, ["not", "a", "module"])
        # A non-str __module__ still has a compile scope, and that is what the
        # rebuilt function gets as its globals.
        self.assertIs(out.__globals__, globals())

    def test_fqn_resolves_only_when_pickle_by_name_lands_on_the_function(self):
        # The shared test behind "rebuild from the code object or not": True
        # only when importing __module__ and walking __qualname__ gets this
        # exact object back, which is what pickle's by-reference path does.
        resolves = GuardsStatePickler._fqn_resolves
        self.assertTrue(resolves(global_func))
        self.assertTrue(resolves(PlainMethods.add))  # a dotted qualname walk

        def local_fn(x):
            return x

        wrapper = functools.wraps(global_func)(lambda x: global_func(x))
        self.assertEqual(
            (wrapper.__module__, wrapper.__qualname__), (__name__, "global_func")
        )
        renamed = types.FunctionType(global_func.__code__, globals(), "global_func")
        renamed.__qualname__ = "no_such_name"
        exec_fn = types.FunctionType(
            global_func.__code__, {"__name__": "_not_in_sys_modules"}, "global_func"
        )
        odd = types.FunctionType(global_func.__code__, globals(), "global_func")
        odd.__module__ = ["not", "a", "module"]  # unhashable: must not TypeError
        walks = types.FunctionType(global_func.__code__, globals(), "global_func")
        walks.__qualname__ = "PlainMethods.<locals>.f"
        # The walk alone would land on `walks`; the <locals> component is
        # refused before it, as pickle refuses it.
        setattr(PlainMethods, "<locals>", types.SimpleNamespace(f=walks))
        self.addCleanup(delattr, PlainMethods, "<locals>")
        # The oracle is pickle itself: every False case fails a by-reference
        # dump. save_global replaces the import/lookup failure with a
        # PicklingError; the C pickler raises a bare AttributeError for a
        # <locals> name below 3.14 and PicklingError from 3.14 on, and from 3.14
        # on lets the import's TypeError through for a non-str __module__.
        new_pickle = sys.version_info >= (3, 14)
        locals_exc = pickle.PicklingError if new_pickle else AttributeError
        unhashable_exc = TypeError if new_pickle else pickle.PicklingError
        cases = {
            "locals": (local_fn, locals_exc),
            "locals_component_that_walks": (walks, locals_exc),
            "wraps_wrapper": (wrapper, pickle.PicklingError),
            "bad_qualname": (renamed, pickle.PicklingError),
            "module_not_imported": (exec_fn, pickle.PicklingError),
            "unhashable_module": (odd, unhashable_exc),
        }
        for case, (fn, exc) in cases.items():
            with self.subTest(case=case):
                self.assertFalse(resolves(fn))
                with self.assertRaises(exc):
                    pickle.dumps(fn)

    def test_snapshot_survives_a_cleanup_hook_pop_during_the_loop(self):
        # A CleanupHook fires from a weakref callback, so it can pop a name
        # Dynamo installed out of a traced module's dict between two iterations
        # of the snapshot loop, where iterating the live dict raised
        # RuntimeError. The pop below is a real hook; only its timing is
        # forced, since in production it depends on where the process-wide GC
        # counter stands when the dump begins.
        scope = {"__name__": "_scope_popped_mid_snapshot", "X": 1, "Y": 2}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        hook = CleanupHook.create(scope, "__compiled_fn_0", global_func)
        unpatched = GuardsStatePickler._prune
        popped = False

        def prune(pickler, value, reason):
            nonlocal popped
            if reason == "unguarded function global" and not popped:
                popped = True
                hook()
            return unpatched(pickler, value, reason)

        buf = io.BytesIO()
        with mock.patch.object(GuardsStatePickler, "_prune", prune):
            GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        self.assertNotIn("__compiled_fn_0", scope)
        # The snapshot's key set is the live dict's as of loop entry, which is
        # what a guard on the scope's shape was baked against.
        self.assertIn("__compiled_fn_0", load_guards_state(buf.getvalue()).__globals__)

    def test_snapshot_of_a_scope_without_builtins_stays_without(self):
        # A hand-built globals dict may lack __builtins__ (FunctionType reads
        # the key, never writes it); the snapshot must not add one, or a guard
        # on the dict's shape would compare a key the live dict does not have.
        scope = {"__name__": "_scope_without_builtins", "X": 1}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        self.assertNotIn("__builtins__", out.__globals__)
        self.assertEqual(set(out.__globals__), set(scope))

    def test_snapshot_of_an_unguarded_builtins_dict_stays_a_dict(self):
        # The exemption does not depend on the registration: a scope whose
        # __builtins__ no guard read still comes back the live dict, since
        # FunctionType and a guard walking the slot both read it as one.
        scope = {"__name__": "_scope_with_builtins", "__builtins__": builtins.__dict__}
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        buf = io.BytesIO()
        GuardsStatePickler({id(fn): fn, id(scope): scope}, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        # By reference, which no copy could be: carrying the dict whole puts
        # the dump of this scope alone at ~6 KB.
        self.assertIs(out.__globals__["__builtins__"], builtins.__dict__)

    def test_snapshot_exempts_the_builtins_dict_under_dynamos_own_alias(self):
        # A traced module's own globals hold builtins.__dict__ twice: under
        # __builtins__ and under the __builtins_dict___N Dynamo installs, the
        # same object. The exemption is on the value, so both travel by
        # reference; keying it on the name would carry the alias as a ~6 KB copy.
        scope = {
            "__name__": "_scope_with_builtins_alias",
            "__builtins__": builtins.__dict__,
            "__builtins_dict___0": builtins.__dict__,
        }
        fn = types.FunctionType(global_func.__code__, scope, "global_func")
        gtv = {id(fn): fn, id(scope): scope, id(builtins.__dict__): builtins.__dict__}
        buf = io.BytesIO()
        GuardsStatePickler(gtv, {}, {}, {}, buf).dump(fn)
        out = load_guards_state(buf.getvalue())
        self.assertIs(out.__globals__["__builtins_dict___0"], builtins.__dict__)

    def test_reduce_keeps_a_none_valued_cell(self):
        # None is a value, not an empty cell; see
        # FunctionPicklerBase._set_cell_contents. None is a literal, so the cell
        # is carried without any guard registering it.
        def outer():
            scale = None

            def inner():
                return scale

            return inner

        fn = outer()
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertFalse(_cell_is_empty(out.__closure__[0]))
        self.assertIsNone(out())

    def test_reduce_preserves_a_self_referential_cell(self):
        # A recursive local function's cell holds the function itself. With the
        # contents as a reduce ARGUMENT, fn -> __closure__ -> cell -> fn recursed
        # until the pickler overflowed (a package bypass); as STATE the cell is
        # memoized before its contents, so the cycle terminates.
        def outer():
            def fact(n):
                return 1 if n <= 1 else n * fact(n - 1)

            return fact

        fn = outer()
        buf = io.BytesIO()
        # The cell's contents is fn itself, which is kept, so the cell is carried.
        GuardsStatePickler({id(fn): fn}, {}, {}, {}, buf).dump({"fn": fn})
        out = load_guards_state(buf.getvalue())["fn"]
        self.assertIs(out.__closure__[0].cell_contents, out)
        self.assertEqual(out(5), 120)

    def test_bound_method_under_a_name_self_lacks(self):
        # types.MethodType can bind a function under a name self has no
        # attribute for. _reduce_bound_method looked that name up unguarded,
        # and the AttributeError bypassed the package instead of carrying the
        # function and self explicitly.
        m = types.MethodType(global_add, Inputs(1, 2))
        self.assertFalse(hasattr(m.__self__, "global_add"))
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, Inputs)

    def test_bound_method_under_a_slot_name(self):
        # A method bound under a __slots__ member-descriptor name: getattr(self,
        # name) hands back the raw function stored in the slot, not a bound
        # method, so pickle's default reconstruction would load a function where
        # a method was. _reduce_bound_method carries the function and self
        # explicitly; that also covers a slot holding a self-bound method, whose
        # cycle means the slot is restored only after the method is rebuilt.
        obj = SlottedByName()
        obj.global_add = global_add
        m = types.MethodType(global_add, obj)
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, SlottedByName)

    def test_bound_method_on_a_getattr_proxy_is_not_probed(self):
        # self defines __getattr__, so probing getattr(self, name) to check
        # resolution would run user code and can recurse. _reduce_bound_method
        # carries the function and self explicitly without reading the instance.
        m = types.MethodType(global_add, GetattrProxy())
        buf = io.BytesIO()
        GetattrProxy.probed.clear()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        # pickle itself may look protocol names up on the instance (3.10 probes
        # __getstate__), so pin only that the METHOD name was never probed.
        self.assertNotIn("global_add", GetattrProxy.probed)
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIsInstance(out.__self__, GetattrProxy)

    def test_bound_method_whose_probe_raises_is_carried_explicitly(self):
        # A __getattribute__ override (or a property, or a metaclass
        # __getattr__) can raise anything from the resolution probe; that must
        # fall back to the explicit reduce, not escape the reducer.
        m = types.MethodType(global_add, RaisingProbes())
        pickler = GuardsStatePickler({}, {}, {}, {}, io.BytesIO())
        reduced = pickler._reduce_bound_method(m)
        self.assertIsNotNone(reduced)
        self.assertIs(reduced[1][0], global_add)

    def test_bound_method_the_class_resolves_falls_through(self):
        # A method the class MRO resolves back to, and a classmethod, take
        # pickle's default getattr() reconstruction.
        pickler = GuardsStatePickler({}, {}, {}, {}, io.BytesIO())
        self.assertIsNone(pickler._reduce_bound_method(PlainMethods().add))
        self.assertIsNone(pickler._reduce_bound_method(PlainMethods.make))

    def test_bound_method_over_a_staticmethod_name(self):
        # getattr(self, name) resolves, but to the raw function: pickle's default
        # reconstruction would load a function where a bound method was.
        m = types.MethodType(global_add, StaticHolder())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIsInstance(out, types.MethodType)
        self.assertIs(out.__func__, global_add)

    def test_bound_method_of_a_partial(self):
        # MethodType accepts any callable; a functools.partial has no __name__,
        # so there is nothing to probe and the method is carried explicitly.
        m = types.MethodType(functools.partial(global_add), Inputs(1, 2))
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": m})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__.func, global_add)
        self.assertIsInstance(out.__self__, Inputs)

    def test_bound_method_of_a_module_keeps_its_function(self):
        # nn.Module defines __getattr__, so every module method is carried
        # explicitly. That is also what keeps the right function: a module whose
        # class cannot be pickled by reference is rebuilt as a bare nn.Module, on
        # which a getattr() reconstruction would resolve "forward" to
        # nn.Module's own placeholder. The call is what pins that (the
        # placeholder raises NotImplementedError); the two name assertions just
        # record what the rebuild carries, and the name path itself is pinned by
        # test_rebuilt_locals_function_keeps_its_name.
        class Local(torch.nn.Module):
            def forward(self, x):
                return x + 1

        mod = Local()
        buf = io.BytesIO()
        GuardsStatePickler({id(mod): mod}, {}, {}, {}, buf).dump({"m": mod.forward})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__self__), torch.nn.Module)
        self.assertEqual(out.__func__.__name__, "forward")
        self.assertEqual(out.__func__.__code__.co_name, "forward")
        self.assertEqual(out(torch.ones(1)), torch.ones(1) + 1)

    def test_bound_method_monkeypatched_onto_a_plain_instance(self):
        # A method stored in the instance __dict__ (a plain receiver: an
        # nn.Module takes the __getattr__ gate first) resolves only after self
        # is restored, so pickle's getattr() reconstruction would miss it; the
        # pair carries it.
        obj = PlainMethods()
        obj.global_add = types.MethodType(global_add, obj)
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": obj.global_add})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(out.__func__, global_add)
        self.assertIs(type(out.__self__), PlainMethods)
        self.assertEqual(out(1), 2)

    def test_bound_method_whose_func_raises_on_name_takes_the_pair(self):
        # __func__ is an arbitrary callable; a proxy whose __getattr__ raises
        # something other than AttributeError for __name__ must not escape the
        # reducer.
        method = types.MethodType(RaisingNameProxy(), PlainMethods())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": method})
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__func__), RaisingNameProxy)
        self.assertEqual(out(3), 3)
        # A receiver whose class defines __getattr__ takes the pair at the gate,
        # so the name is never asked for: this pins the read as being BELOW that
        # gate, not merely inside the try.
        RaisingNameProxy.probed.clear()
        method = types.MethodType(RaisingNameProxy(), GetattrProxy())
        buf = io.BytesIO()
        GuardsStatePickler({}, {}, {}, {}, buf).dump({"m": method})
        self.assertNotIn("__name__", RaisingNameProxy.probed)
        out = load_guards_state(buf.getvalue())["m"]
        self.assertIs(type(out.__func__), RaisingNameProxy)
        self.assertIs(type(out.__self__), GetattrProxy)
        self.assertEqual(out(3), 3)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
