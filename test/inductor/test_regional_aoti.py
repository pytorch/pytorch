# Owner(s): ["module: inductor"]
"""Tests for the experimental torch._inductor.regional_aoti API."""

import copy
import dataclasses
import enum
import pickle
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils._pytree as pytree
from torch._inductor import regional_aoti
from torch._inductor.regional_aoti import RegionConfig
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import tensor_is_aligned
from torch.nn.utils.parametrize import register_parametrization
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    TEST_NUMPY,
)
from torch.testing._internal.two_tensor import TwoTensor


# ---------------------------------------------------------------------------
# Test modules
# ---------------------------------------------------------------------------
class GoodBlock(nn.Module):
    """A cleanly exportable region (marked on the class)."""

    def __init__(self, dim=8):
        super().__init__()
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.lin2(torch.relu(self.lin1(x)))


regional_aoti.mark_region(GoodBlock)


class MarkedRootBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x):
        return torch.relu(self.lin(x))


regional_aoti.mark_region(MarkedRootBlock)


class PlainBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x):
        return self.lin(x)


class OuterNested(nn.Module):
    """Marked outer region containing a marked inner region."""

    def __init__(self, dim=8):
        super().__init__()
        self.inner = GoodBlock(dim)  # also marked

    def forward(self, x):
        return self.inner(x)


regional_aoti.mark_region(OuterNested)


class SingleGoodModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.pre = nn.Linear(dim, dim)
        self.good = GoodBlock(dim)

    def forward(self, x):
        return self.good(torch.relu(self.pre(x)))


class ConditionalModel(nn.Module):
    """The marked region is only reached when ``use_region`` is True."""

    def __init__(self, dim=8):
        super().__init__()
        self.region = GoodBlock(dim)
        self.fallback_lin = nn.Linear(dim, dim)

    def forward(self, x, use_region: bool):
        if use_region:
            return self.region(x)
        return self.fallback_lin(x)


class MiddleRegionModel(nn.Module):
    """Marked region sits between two unmarked eager modules."""

    def __init__(self, dim=8):
        super().__init__()
        self.pre = nn.Linear(dim, dim)  # unmarked, before the region
        self.mid = GoodBlock(dim)  # marked region
        self.post = nn.Linear(dim, dim)  # unmarked, after the region

    def forward(self, x):
        return self.post(self.mid(torch.relu(self.pre(x))))


# ---------------------------------------------------------------------------
# Discovery (device-agnostic: no compilation)
# ---------------------------------------------------------------------------
class RegionDiscoveryTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_class_marked_submodule_is_discovered(self):
        model = SingleGoodModel()
        regions = regional_aoti._find_marked_regions(model)
        self.assertEqual([r.name for r in regions], ["good"])

    def test_marked_root_module_is_a_region(self):
        model = MarkedRootBlock()
        regions = regional_aoti._find_marked_regions(model)
        self.assertEqual([r.name for r in regions], [""])

    def test_class_mark_skips_subclass_with_own_forward(self):
        class ShiftedGoodBlock(GoodBlock):
            def forward(self, x):
                return super().forward(x) + 1

        model = ShiftedGoodBlock()
        self.assertEqual(regional_aoti._find_marked_regions(model), [])

    def test_class_mark_applies_to_subclass_inheriting_forward(self):
        class WideGoodBlock(GoodBlock):
            def __init__(self):
                super().__init__(dim=16)

        regions = regional_aoti._find_marked_regions(WideGoodBlock())
        self.assertEqual([r.name for r in regions], [""])

    def test_class_mark_survives_parametrization_class_swap(self):
        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2))
        class Scale(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8))

            def forward(self, x):
                return x * self.weight

        class Double(nn.Module):
            def forward(self, weight):
                return weight * 2

        model = Scale()
        regional_aoti.mark_region(model, config=RegionConfig(atol=1e-4))
        register_parametrization(model, "weight", Double())
        self.assertIsNot(type(model), Scale)

        (region,) = regional_aoti._find_marked_regions(model)
        self.assertEqual(region.config.rtol, 1e-2)
        self.assertEqual(region.config.atol, 1e-4)

    @unittest.skipIf(not dist.is_available(), "requires torch.distributed")
    def test_class_mark_survives_fsdp_and_replicate_class_swaps(self):
        from torch.distributed._composable.replicate import DDP
        from torch.distributed.fsdp import FSDPModule

        for wrapper in (FSDPModule, DDP):
            with self.subTest(wrapper=wrapper.__name__):
                model = GoodBlock()
                model.__class__ = type(
                    f"{wrapper.__name__}GoodBlock", (wrapper, GoodBlock), {}
                )
                (region,) = regional_aoti._find_marked_regions(model)
                self.assertIs(region.module, model)

    def test_class_marks_merge_along_inherited_forward(self):
        dim_spec = {"x": {0: torch.export.Dim("batch")}}

        @regional_aoti.mark_region(
            config=RegionConfig(dynamic_shapes=dim_spec, rtol=1e-1)
        )
        class Base(PlainBlock):
            pass

        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2))
        class Child(Base):
            pass

        @regional_aoti.mark_region(config=RegionConfig(atol=1e-4))
        class OwnForward(Base):
            def forward(self, x):
                return super().forward(x)

        (child,) = regional_aoti._find_marked_regions(Child())
        self.assertEqual(child.config.dynamic_shapes, dim_spec)
        self.assertEqual(child.config.rtol, 1e-2)

        (own,) = regional_aoti._find_marked_regions(OwnForward())
        self.assertIsNone(own.config.dynamic_shapes)
        self.assertEqual(own.config.rtol, 1e-3)
        self.assertEqual(own.config.atol, 1e-4)

    def test_class_mark_applies_only_where_its_forward_is_used(self):
        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2))
        class Tagged(nn.Module):
            def forward(self, x):
                return x

        class TaggedFirst(Tagged, PlainBlock):
            pass

        class TaggedLast(PlainBlock, Tagged):
            pass

        @regional_aoti.mark_region
        class TaggedPlain(PlainBlock):
            pass

        class Override(PlainBlock):
            def forward(self, x):
                return super().forward(x) + 1

        # The MRO puts TaggedPlain before Override, but forward is Override's.
        class Diamond(TaggedPlain, Override):
            pass

        (region,) = regional_aoti._find_marked_regions(TaggedFirst())
        self.assertEqual(region.config.rtol, 1e-2)
        self.assertEqual(regional_aoti._find_marked_regions(TaggedLast()), [])
        self.assertEqual(regional_aoti._find_marked_regions(Diamond()), [])

    def test_mark_region_rejects_class_without_forward(self):
        class Mixin(nn.Module):
            pass

        with self.assertRaisesRegex(TypeError, "needs a module with a forward"):
            regional_aoti.mark_region(Mixin)

    def test_mark_region_rejects_instance_without_forward(self):
        layers = nn.ModuleList([GoodBlock(), GoodBlock()])
        with self.assertRaisesRegex(TypeError, "needs a module with a forward"):
            regional_aoti.mark_region(layers)
        with self.assertRaisesRegex(TypeError, "needs a module with a forward"):
            regional_aoti.mark_region(nn.ModuleDict({"good": GoodBlock()}))

        model = nn.Module()
        model.layers = layers
        names = [r.name for r in regional_aoti._find_marked_regions(model)]
        self.assertEqual(names, ["layers.0", "layers.1"])

        patched = nn.Module()
        patched.forward = lambda x: x
        self.assertIs(regional_aoti.mark_region(patched), patched)

    def test_marking_again_replaces_config(self):
        class Remarked(PlainBlock):
            pass

        for target in (PlainBlock(), Remarked):
            with self.subTest(target=target):
                regional_aoti.mark_region(target, config=RegionConfig(rtol=1e-2))
                regional_aoti.mark_region(target, config=RegionConfig(atol=1e-4))
                model = target() if isinstance(target, type) else target
                (region,) = regional_aoti._find_marked_regions(model)
                self.assertEqual(region.config.rtol, 1e-3)
                self.assertEqual(region.config.atol, 1e-4)

    def test_mark_region_works_as_class_decorator(self):
        @regional_aoti.mark_region
        class Bare(PlainBlock):
            pass

        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2))
        class Configured(PlainBlock):
            pass

        model = nn.Module()
        model.bare = Bare()
        model.configured = Configured()
        regions = {r.name: r for r in regional_aoti._find_marked_regions(model)}
        self.assertEqual(sorted(regions), ["bare", "configured"])
        self.assertEqual(regions["configured"].config.rtol, 1e-2)

    def test_mark_region_rejects_non_module_class(self):
        with self.assertRaisesRegex(TypeError, "only nn.Module classes"):

            @regional_aoti.mark_region
            class NotAModule:
                pass

    def test_programmatic_mark_region(self):
        model = PlainBlock()
        self.assertEqual(regional_aoti._find_marked_regions(model), [])
        regional_aoti.mark_region(model)
        regions = regional_aoti._find_marked_regions(model)
        self.assertEqual([r.name for r in regions], [""])

    def test_mark_region_on_submodule_instance(self):
        # mark_region() on a plain submodule *instance* is discovered too.
        model = SingleGoodModel()
        regional_aoti.mark_region(model.pre)
        names = [r.name for r in regional_aoti._find_marked_regions(model)]
        self.assertEqual(names, ["pre", "good"])

    def test_instance_mark_leaves_class_unmarked(self):
        regional_aoti.mark_region(PlainBlock())
        self.assertEqual(regional_aoti._find_marked_regions(PlainBlock()), [])

    def test_sibling_whose_name_extends_another_is_not_nested(self):
        model = nn.Module()
        model.blk = regional_aoti.mark_region(PlainBlock())
        model.blk2 = regional_aoti.mark_region(PlainBlock())
        names = [r.name for r in regional_aoti._find_marked_regions(model)]
        self.assertEqual(names, ["blk", "blk2"])

    def test_nested_regions_returns_top_level_only(self):
        model = OuterNested()
        regions = regional_aoti._find_marked_regions(model)
        # Only the outer region; the nested "inner" is skipped.
        self.assertEqual([r.name for r in regions], [""])

    def test_config_carried_through(self):
        dim_spec = {"x": {0: torch.export.Dim("batch")}}

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(x)

        regional_aoti.mark_region(
            M, config=regional_aoti.RegionConfig(dynamic_shapes=dim_spec)
        )

        regions = regional_aoti._find_marked_regions(M())
        self.assertEqual(len(regions), 1)
        self.assertIsInstance(regions[0].config, RegionConfig)
        self.assertEqual(regions[0].config.dynamic_shapes, dim_spec)

    def test_config_survives_deepcopy_of_instance_marked_module(self):
        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2))
        class ClassMarked(PlainBlock):
            pass

        model = ClassMarked()
        regional_aoti.mark_region(model, config=RegionConfig(atol=1e-4))
        (region,) = regional_aoti._find_marked_regions(copy.deepcopy(model))
        self.assertEqual(region.config.rtol, 1e-2)
        self.assertEqual(region.config.atol, 1e-4)
        self.assertIsNone(region.config.dynamic_shapes)
        self.assertIsNone(region.config.inductor_configs)

    def test_unset_sentinel_survives_pickle(self):
        config = pickle.loads(pickle.dumps(RegionConfig(rtol=1e-2)))
        self.assertIs(config.atol, regional_aoti._UNSET)

    def test_instance_config_overrides_class_config_per_field(self):
        @regional_aoti.mark_region(config=RegionConfig(rtol=1e-2, atol=1e-2))
        class ClassMarked(PlainBlock):
            pass

        model = ClassMarked()
        regional_aoti.mark_region(model, config=RegionConfig(rtol=None, atol=1e-4))
        (region,) = regional_aoti._find_marked_regions(model)
        self.assertIsNone(region.config.rtol)
        self.assertEqual(region.config.atol, 1e-4)

    def test_unset_fields_use_defaults(self):
        model = regional_aoti.mark_region(PlainBlock())
        (region,) = regional_aoti._find_marked_regions(model)
        self.assertEqual(region.config.rtol, 1e-3)
        self.assertEqual(region.config.atol, 1e-3)
        self.assertIsNone(region.config.dynamic_shapes)
        self.assertIsNone(region.config.inductor_configs)

    def test_region_config_is_keyword_only(self):
        with self.assertRaises(TypeError):
            RegionConfig(None, None, 1e-2)

    def test_region_config_rejects_positional_dynamic_shapes(self):
        with self.assertRaisesRegex(TypeError, "dict keyed by forward argument"):
            RegionConfig(dynamic_shapes=({0: torch.export.Dim("batch")},))

    def test_region_config_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RegionConfig().rtol = 1e-2

    def test_every_config_field_has_a_default(self):
        self.assertEqual(
            {field.name for field in dataclasses.fields(RegionConfig)},
            set(regional_aoti._CONFIG_DEFAULTS),
        )

    def test_config_containers_are_immutable(self):
        inductor_configs = {"max_autotune": True}
        config = RegionConfig(inductor_configs=inductor_configs)
        model = regional_aoti.mark_region(PlainBlock(), config=config)
        inductor_configs["aot_inductor.package"] = True

        (region,) = regional_aoti._find_marked_regions(model)
        self.assertEqual(region.config.inductor_configs, {"max_autotune": True})
        with self.assertRaises(TypeError):
            region.config.inductor_configs["aot_inductor.package"] = True
        with self.assertRaises(TypeError):
            config.inductor_configs["aot_inductor.package"] = True
        self.assertEqual(hash(config), hash(RegionConfig(**vars(config))))

    def test_thawed_config_works_with_export_and_compile_options(self):
        class Inputs(nn.Module):
            def forward(self, x, pair, mapping):
                return x + pair[0] + mapping["a"]

        batch = torch.export.Dim("batch")
        config = RegionConfig(
            dynamic_shapes={
                "x": {0: batch},
                "pair": [{0: batch}],
                "mapping": {"a": {0: batch}},
            },
            inductor_configs={"max_autotune": True},
        )
        args = (torch.randn(4, 2), [torch.randn(4, 2)], {"a": torch.randn(4, 2)})
        ep = torch.export.export(
            Inputs(), args, dynamic_shapes=regional_aoti._thaw(config.dynamic_shapes)
        )
        batch_sizes = [
            node.meta["val"].shape[0]
            for node in ep.graph.nodes
            if node.op == "placeholder"
        ]
        self.assertEqual(len(batch_sizes), 3)
        self.assertTrue(all(isinstance(size, torch.SymInt) for size in batch_sizes))

        # aoti_compile_and_package writes into the dict it receives.
        inductor_configs = regional_aoti._thaw(config.inductor_configs)
        inductor_configs["aot_inductor.package"] = True
        self.assertEqual(config.inductor_configs, {"max_autotune": True})

    def test_nested_dynamic_shapes_are_copied(self):
        dim_spec = {"x": {0: torch.export.Dim("batch")}}

        @regional_aoti.mark_region(config=RegionConfig(dynamic_shapes=dim_spec))
        class ClassMarked(PlainBlock):
            pass

        dim_spec["x"][1] = torch.export.Dim("caller_edit")
        (region,) = regional_aoti._find_marked_regions(ClassMarked())
        self.assertEqual(list(region.config.dynamic_shapes["x"]), [0])
        self.assertIs(region.config.dynamic_shapes["x"][0], dim_spec["x"][0])

        with self.assertRaises(TypeError):
            region.config.dynamic_shapes["x"][1] = torch.export.Dim("result_edit")

    def test_region_config_validates_values(self):
        with self.assertRaisesRegex(TypeError, "rtol must be a number"):
            RegionConfig(rtol="1e-2")
        with self.assertRaisesRegex(TypeError, "atol must be a number"):
            RegionConfig(atol=True)
        with self.assertRaisesRegex(ValueError, "atol must be >= 0"):
            RegionConfig(atol=-1e-3)
        with self.assertRaisesRegex(ValueError, "rtol must be >= 0"):
            RegionConfig(rtol=float("nan"))
        with self.assertRaisesRegex(TypeError, "inductor_configs must be a dict"):
            RegionConfig(inductor_configs=["max_autotune"])
        with self.assertRaisesRegex(TypeError, "dict keyed by forward argument"):
            RegionConfig(dynamic_shapes={0: torch.export.Dim("batch")})
        with self.assertRaisesRegex(TypeError, "dict keyed by forward argument"):
            RegionConfig(dynamic_shapes=[{0: torch.export.Dim("batch")}])
        config = RegionConfig(rtol=0, inductor_configs={"aot_inductor.package": True})
        self.assertEqual(config.rtol, 0)

    def test_inductor_config_keys_are_left_to_compile_time(self):
        with mock.patch(
            "torch._inductor.codegen.common.init_backend_registration"
        ) as init:
            config = RegionConfig(
                inductor_configs={"max-autotune": True, "not_a_real_option": 1}
            )
        init.assert_not_called()
        self.assertEqual(
            config.inductor_configs, {"max-autotune": True, "not_a_real_option": 1}
        )
        with self.assertRaisesRegex(TypeError, "dict keyed by config name"):
            RegionConfig(inductor_configs={1: True})

    def test_discovery_computes_each_module_config_once(self):
        shared = PlainBlock()
        model = nn.Sequential(*[nn.Sequential(shared) for _ in range(4)])
        regional_aoti.mark_region(model[0])
        with mock.patch.object(
            regional_aoti,
            "_get_region_config",
            wraps=regional_aoti._get_region_config,
        ) as get_config:
            regional_aoti._find_marked_regions(model)
        unique_modules = len({id(m) for m in model.modules()})
        self.assertEqual(get_config.call_count, unique_modules)

    def test_region_config_repr_shows_unset(self):
        self.assertIn("rtol=_UNSET", repr(RegionConfig()))

    def test_mark_region_rejects_invalid_arguments(self):
        with self.assertRaisesRegex(TypeError, "config must be RegionConfig"):
            regional_aoti.mark_region(PlainBlock(), config={"rtol": 0.01})
        with self.assertRaisesRegex(TypeError, "expects an nn.Module"):
            regional_aoti.mark_region(object())
        with self.assertRaisesRegex(TypeError, "expects an nn.Module"):
            regional_aoti.mark_region(None)

    def test_alias_paths_are_preserved(self):
        class Aliased(nn.Module):
            def __init__(self):
                super().__init__()
                shared = PlainBlock()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x) + self.right(x)

        model = Aliased()
        (region,) = regional_aoti._find_marked_regions(model)
        self.assertEqual(region.name, "left")
        self.assertIs(region.module, model.left)
        self.assertEqual(region.aliases, ["left", "right"])

    def test_submodule_shared_by_two_regions_is_allowed(self):
        shared = PlainBlock()
        regional_aoti.mark_region(shared)
        first = nn.Sequential(shared)
        second = nn.Sequential(shared, nn.Linear(8, 8))
        regional_aoti.mark_region(first)
        regional_aoti.mark_region(second)
        model = nn.Sequential(first, second)

        regions = regional_aoti._find_marked_regions(model)

        self.assertEqual([r.name for r in regions], ["0", "1"])

    def test_discovery_handles_module_cycles(self):
        root = nn.Module()
        root.block = regional_aoti.mark_region(PlainBlock())
        root.block.back = root
        self.assertEqual(len(list(root.named_modules())), 3)

        (region,) = regional_aoti._find_marked_regions(root)
        self.assertEqual(region.aliases, ["block"])

    def test_discovery_handles_cycle_through_unmarked_module(self):
        root = nn.Module()
        root.a = nn.Module()
        root.a.back = root
        root.a.m = regional_aoti.mark_region(PlainBlock())

        (region,) = regional_aoti._find_marked_regions(root)
        self.assertEqual(region.aliases, ["a.m"])

    def test_self_cycle_does_not_hide_an_enclosing_region(self):
        # The region's own cycle reaches it before the enclosing region does.
        inner = regional_aoti.mark_region(PlainBlock())
        inner.me = inner
        outer = regional_aoti.mark_region(nn.Sequential(inner))
        root = nn.Module()
        root.outer = outer
        root.inner = inner

        with self.assertRaisesRegex(
            regional_aoti.AOTIRegionDiscoveryError, "crosses a selected-region boundary"
        ):
            regional_aoti._find_marked_regions(root)

    def test_discovery_skips_and_marking_rejects_jit_modules(self):
        class ScriptModuleSubclass(torch.jit.ScriptModule):
            pass

        example = torch.randn(1, 8)
        model = nn.Module()
        # Scripted and traced modules share the ScriptModule subclass guard.
        # Exercise it with retained public construction, not retired compilers.
        model.scripted = torch.jit.ScriptModule()
        model.subclassed = ScriptModuleSubclass()
        for target in (model.scripted, model.subclassed):
            target.define("def forward(self, x: Tensor) -> Tensor:\n    return x\n")
        model.copied = copy.deepcopy(model.scripted)
        for target in (model.scripted, model.subclassed, model.copied):
            self.assertEqual(target(example), example)
        self.assertEqual(regional_aoti._find_marked_regions(model), [])

        for target in (
            model.scripted,
            model.subclassed,
            model.copied,
            torch.jit.ScriptModule,
            ScriptModuleSubclass,
        ):
            with self.subTest(target=target):
                with self.assertRaisesRegex(TypeError, "TorchScript"):
                    regional_aoti.mark_region(target)

        model.good = GoodBlock()
        names = [r.name for r in regional_aoti._find_marked_regions(model)]
        self.assertEqual(names, ["good"])

    def test_discovery_visits_each_shared_module_once(self):
        # 2**30 paths lead to the leaf, but only 32 distinct modules exist.
        node = PlainBlock()
        for _ in range(30):
            parent = nn.Module()
            parent.left = node
            parent.right = node
            node = parent
        model = nn.Module()
        model.tower = node
        model.head = regional_aoti.mark_region(PlainBlock())
        with mock.patch.object(
            regional_aoti,
            "_get_region_config",
            wraps=regional_aoti._get_region_config,
        ) as get_config:
            regions = regional_aoti._find_marked_regions(model)
        self.assertEqual([r.name for r in regions], ["head"])
        self.assertEqual(get_config.call_count, len(list(model.modules())))

    def test_instance_mark_survives_pickle(self):
        dim_spec = {"x": {0: torch.export.Dim("batch")}}
        model = regional_aoti.mark_region(
            PlainBlock(), config=RegionConfig(rtol=1e-2, dynamic_shapes=dim_spec)
        )
        (region,) = regional_aoti._find_marked_regions(
            pickle.loads(pickle.dumps(model))
        )
        self.assertEqual(region.config.rtol, 1e-2)
        self.assertEqual(list(region.config.dynamic_shapes["x"]), [0])

    def test_alias_crossing_a_region_boundary_is_rejected(self):
        class Crossing(nn.Module):
            def __init__(self):
                super().__init__()
                shared = PlainBlock()
                regional_aoti.mark_region(shared)
                self.outer = GoodBlock()
                self.outer.inner = shared
                self.top = shared

            def forward(self, x):
                return self.top(self.outer(x))

        with self.assertRaisesRegex(
            regional_aoti.AOTIRegionDiscoveryError, "crosses a selected-region boundary"
        ):
            regional_aoti._find_marked_regions(Crossing())


# ---------------------------------------------------------------------------
# Capture (device-agnostic: eager forward only)
# ---------------------------------------------------------------------------
class RegionCaptureTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_capture_records_input_at_region_boundary(self):
        model = MiddleRegionModel()
        x = torch.randn(3, 8)
        with torch.no_grad():
            region_input = torch.relu(model.pre(x))
            expected = model(x)
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (x,))
        (r,) = regions
        self.assertEqual(len(r.captured_calls), 1)
        self.assertEqual(len(r.captured_args), 1)
        self.assertEqual(r.captured_args[0], region_input)
        self.assertIsNone(r.status)
        with torch.no_grad():
            self.assertEqual(model(x), expected)

    def test_capture_kwargs(self):
        class KwModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.good = GoodBlock(8)

            def forward(self, x):
                return self.good(x=x)

        model = KwModel()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(2, 8),))
        (r,) = regions
        self.assertEqual(len(r.captured_calls), 1)
        self.assertIn("x", r.captured_kwargs)

    def test_region_not_reached_reported(self):
        model = ConditionalModel()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, 8),), {"use_region": True}
        )
        (r,) = regions
        self.assertEqual(len(r.captured_calls), 1)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, 8),), {"use_region": False}
        )
        self.assertEqual(r.status, "not_reached")
        self.assertEqual(r.captured_calls, [])

    # --- Supported inputs -------------------------------------------------

    @parametrize("clone_inputs", [False, True])
    def test_repeated_tensor_stays_one_object(self, clone_inputs):
        class PairRegion(nn.Module):
            def forward(self, x, y):
                return x + y

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.region = PairRegion()
                regional_aoti.mark_region(self.region)

            def forward(self, x):
                return self.region(x, x)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, 8),), clone_inputs=clone_inputs
        )
        captured_x, captured_y = regions[0].captured_args
        self.assertIs(captured_x, captured_y)

    def test_primitive_leaves_are_supported(self):
        class Block(nn.Module):
            def forward(self, x, **options):
                return x

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        options = {
            "none": None,
            "flag": True,
            "count": 3,
            "scale": 0.5,
            "mode": "sum",
            "dtype": torch.float16,
            "device": torch.device("cpu"),
        }

        regional_aoti.capture_region_inputs(
            block, [region], (torch.randn(2, 8),), options
        )

        self.assertEqual(region.captured_kwargs, options)

    def test_clone_inputs_preserves_non_dense_stride(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.arange(8)[::2]
        regional_aoti.capture_region_inputs(block, [region], (x,), clone_inputs=True)
        captured = region.captured_args[0]
        self.assertEqual(captured, x)
        self.assertEqual(captured.stride(), x.stride())
        self.assertNotEqual(captured.data_ptr(), x.data_ptr())

    def test_clone_inputs_copies_only_the_viewed_span(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.arange(1000.0)[990:]

        regional_aoti.capture_region_inputs(block, [region], (x,))

        captured = region.captured_args[0]
        self.assertEqual(captured, x)
        self.assertEqual(captured.stride(), x.stride())
        # 990 % 4: only the offset within one 16-byte alignment unit is kept.
        self.assertEqual(captured.storage_offset(), 2)
        self.assertEqual(captured.untyped_storage().nbytes(), 12 * x.element_size())

    def test_clone_inputs_preserves_alignment(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        for dtype in (torch.int8, torch.float16, torch.float32, torch.complex128):
            for start in range(18):
                x = torch.ones(64, dtype=dtype)[start:]
                regional_aoti.capture_region_inputs(block, [region], (x,))
                captured = region.captured_args[0]
                self.assertEqual(
                    tensor_is_aligned(captured),
                    tensor_is_aligned(x),
                    msg=f"{dtype} offset {start}",
                )
                self.assertEqual(captured, x)

    def test_clone_inputs_preserves_expanded_stride(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.arange(8).expand(4, 8)

        regional_aoti.capture_region_inputs(block, [region], (x,), clone_inputs=True)

        captured = region.captured_args[0]
        self.assertEqual(captured, x)
        self.assertIsNot(captured, x)
        self.assertEqual(captured.stride(), x.stride())

    def test_clone_inputs_supports_empty_view(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.empty(0).as_strided((0,), (1,), storage_offset=5)

        regional_aoti.capture_region_inputs(block, [region], (x,))

        captured = region.captured_args[0]
        self.assertEqual(captured, x)
        self.assertIsNot(captured, x)
        self.assertEqual(captured.stride(), x.stride())

    def test_capture_snapshots_mutable_registered_dataclass(self):
        @dataclass
        class Box:
            value: int

        torch.export.register_dataclass(Box)

        class Block(nn.Module):
            def forward(self, box):
                return torch.tensor(box.value)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.region = Block()
                regional_aoti.mark_region(self.region)

            def forward(self, box):
                result = self.region(box)
                box.value += 1
                return result

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        box = Box(1)
        regional_aoti.capture_region_inputs(model, regions, (box,))

        (captured_box,) = regions[0].captured_args
        self.assertEqual(captured_box.value, 1)
        self.assertIsNot(captured_box, box)
        self.assertEqual(box.value, 2)

    def test_capture_rebuilds_containers_as_values(self):
        class Block(nn.Module):
            def forward(self, left, right):
                return torch.tensor(left is right)

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        shared = [torch.ones(1)]
        regional_aoti.capture_region_inputs(block, [region], (shared, shared))

        captured_left, captured_right = region.captured_args
        self.assertEqual(captured_left, shared)
        self.assertIsNot(captured_left, shared)
        self.assertIsNot(captured_left, captured_right)
        self.assertIs(captured_left[0], captured_right[0])

    def test_capture_records_inputs_before_existing_pre_hooks(self):
        block = nn.Identity()
        block.register_forward_pre_hook(lambda module, args: (args[0] * 2,))
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2, 8)

        regional_aoti.capture_region_inputs(block, [region], (x,))

        self.assertEqual(region.captured_args[0], x)

    def test_capture_allows_python_module_attribute(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.F = torch.nn.functional

            def forward(self, x):
                return self.F.relu(x)

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2, 8)

        regional_aoti.capture_region_inputs(block, [region], (x,))

        self.assertEqual(region.captured_args[0], x)

    def test_capture_preserves_requires_grad(self):
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2, 8, requires_grad=True)

        regional_aoti.capture_region_inputs(block, [region], (x,))

        captured = region.captured_args[0]
        self.assertTrue(captured.requires_grad)
        self.assertIsNot(captured, x)

    @parametrize("clone_inputs", [False, True])
    def test_capture_preserves_parameter_input_type(self, clone_inputs):
        class Block(nn.Module):
            def forward(self, x):
                return torch.tensor(isinstance(x, nn.Parameter))

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        parameter = nn.Parameter(torch.randn(2, 8))

        regional_aoti.capture_region_inputs(
            block, [region], (parameter,), clone_inputs=clone_inputs
        )

        captured = region.captured_args[0]
        self.assertIsInstance(captured, nn.Parameter)
        self.assertEqual(captured.requires_grad, parameter.requires_grad)

    @parametrize("clone_inputs", [False, True])
    def test_disjoint_splits_of_one_buffer_are_supported(self, clone_inputs):
        class PairRegion(nn.Module):
            def forward(self, q, k):
                return q + k

        block = PairRegion()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        q, k = torch.randn(4, 8).chunk(2)

        regional_aoti.capture_region_inputs(
            block, [region], (q, k), clone_inputs=clone_inputs
        )

        captured_q, captured_k = region.captured_args
        self.assertEqual(captured_q, q)
        self.assertEqual(captured_k, k)

    def test_distinct_meta_tensors_are_supported(self):
        class PairRegion(nn.Module):
            def forward(self, x, y):
                return x

        block = PairRegion()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        args = (torch.empty(2, device="meta"), torch.empty(3, device="meta"))

        regional_aoti.capture_region_inputs(block, [region], args)

        self.assertEqual(len(region.captured_args), 2)

    def test_torch_size_input_keeps_its_type(self):
        class Block(nn.Module):
            def forward(self, x, shape):
                return x.reshape(shape)

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2, 3)

        regional_aoti.capture_region_inputs(block, [region], (x, x.shape))

        self.assertIs(type(region.captured_args[1]), torch.Size)

    def test_default_capture_is_not_changed_by_in_place_region(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.relu_()

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)

        regional_aoti.capture_region_inputs(
            block, [region], (torch.tensor([-1.0, 2.0]),)
        )

        self.assertEqual(region.captured_args[0], torch.tensor([-1.0, 2.0]))

    def test_region_caching_its_input_can_be_called_again(self):
        class Cache(nn.Module):
            def forward(self, mask):
                self.last_mask = mask
                return mask

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.cache = Cache()
                regional_aoti.mark_region(self.cache)

            def forward(self, mask):
                return self.cache(mask) + self.cache(mask)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)

        regional_aoti.capture_region_inputs(model, regions, (torch.ones(2),))

        self.assertEqual(len(regions[0].captured_calls), 2)

    def test_pytree_node_without_keys_function(self):
        class Pair:
            def __init__(self, first, second):
                self.first = first
                self.second = second

        pytree.register_pytree_node(
            Pair,
            lambda pair: ([pair.first, pair.second], None),
            lambda children, _: Pair(*children),
        )
        self.addCleanup(pytree._deregister_pytree_node, Pair)
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2)

        regional_aoti.capture_region_inputs(block, [region], (Pair(x, 1),))
        captured = region.captured_args[0]
        self.assertEqual(captured.first, x)
        self.assertEqual(captured.second, 1)

        with self.assertRaisesRegex(
            regional_aoti.AOTIRegionCaptureError, r"args\[0\]\[1\]: unsupported type"
        ):
            regional_aoti.capture_region_inputs(block, [region], (Pair(x, object()),))

    def test_container_metadata_is_copied(self):
        class Tagged:
            def __init__(self, value, meta):
                self.value = value
                self.meta = meta

        pytree.register_pytree_node(
            Tagged,
            lambda tagged: ([tagged.value], tagged.meta),
            lambda children, meta: Tagged(children[0], meta),
        )
        self.addCleanup(pytree._deregister_pytree_node, Tagged)
        block = nn.Identity()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        meta = {"lengths": [1, 2]}

        regional_aoti.capture_region_inputs(
            block, [region], (Tagged(torch.ones(1), meta),)
        )
        meta["lengths"].append(3)

        self.assertEqual(region.captured_args[0].meta, {"lengths": [1, 2]})

    def test_dict_keys_keep_their_identity(self):
        class Key:
            pass

        key = Key()

        class Block(nn.Module):
            def forward(self, table):
                return table[key]

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        x = torch.randn(2)

        regional_aoti.capture_region_inputs(block, [region], ({key: x},))

        (table,) = region.captured_args
        self.assertIs(next(iter(table)), key)
        self.assertEqual(block(table), x)

    # --- Rejected inputs --------------------------------------------------

    def _assert_capture_rejects(self, block, args, clone_inputs, message):
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        with self.assertRaisesRegex(regional_aoti.AOTIRegionCaptureError, message):
            regional_aoti.capture_region_inputs(
                block, [region], args, clone_inputs=clone_inputs
            )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_non_pytree_objects(self, clone_inputs):
        @dataclass
        class Unregistered:
            tensor: torch.Tensor

        class Slotted:
            __slots__ = ("tensor",)

            def __init__(self, tensor):
                self.tensor = tensor

        x = torch.randn(2, 8)
        for value, path in [
            (Unregistered(x), r"args\[0\]"),
            (Slotted(x), r"args\[0\]"),
            ([{"key": Slotted(x)}], r"args\[0\]\[0\]\['key'\]"),
        ]:
            with self.subTest(value=type(value).__name__):
                self._assert_capture_rejects(
                    nn.Identity(), (value,), clone_inputs, path + ": unsupported type"
                )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_tensor_dict_keys(self, clone_inputs):
        self._assert_capture_rejects(
            nn.Identity(),
            ({torch.randn(2): 1},),
            clone_inputs,
            r"args\[0\]: tensors in container keys",
        )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_tensor_subclasses(self, clone_inputs):
        class Sub(torch.Tensor):
            pass

        x = torch.randn(2, 8)
        for value in (x.as_subclass(Sub), TwoTensor(x, x.clone())):
            with self.subTest(value=type(value).__name__):
                self._assert_capture_rejects(
                    nn.Identity(),
                    (value,),
                    clone_inputs,
                    f"tensor subclass {type(value).__name__}",
                )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_non_strided_layouts(self, clone_inputs):
        dense = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        for value in (dense.to_sparse(), dense.to_sparse_csr()):
            with self.subTest(layout=str(value.layout)):
                self._assert_capture_rejects(
                    nn.Identity(), (value,), clone_inputs, "only strided, non-nested"
                )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_conjugate_and_negative_views(self, clone_inputs):
        for value in (
            torch.randn(4, dtype=torch.complex64).conj(),
            torch._neg_view(torch.arange(8.0)),
        ):
            with self.subTest(is_conj=value.is_conj()):
                self._assert_capture_rejects(
                    nn.Identity(), (value,), clone_inputs, "conjugate or negative"
                )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_overlapping_tensors(self, clone_inputs):
        class PairRegion(nn.Module):
            def forward(self, x, y):
                return x + y

        x = torch.randn(2, 8)
        line = torch.arange(8.0)
        for name, pair in [
            ("view", (x, x.view_as(x))),
            ("detach", (x, x.detach())),
            ("interleaved", (line[::2], line[1::2])),
        ]:
            with self.subTest(case=name):
                self._assert_capture_rejects(
                    PairRegion(),
                    pair,
                    clone_inputs,
                    r"args\[1\]: overlaps memory with args\[0\]",
                )

    @unittest.skipIf(not TEST_NUMPY, "requires numpy")
    @parametrize("clone_inputs", [False, True])
    def test_rejects_tensors_aliasing_one_numpy_array(self, clone_inputs):
        import numpy as np

        class PairRegion(nn.Module):
            def forward(self, x, y):
                return x + y

        array = np.zeros(4, dtype=np.float32)
        self._assert_capture_rejects(
            PairRegion(),
            (torch.from_numpy(array), torch.from_numpy(array)),
            clone_inputs,
            r"args\[1\]: overlaps memory with args\[0\]",
        )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_nested_and_quantized_tensors(self, clone_inputs):
        nested = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        quantized = torch.quantize_per_tensor(torch.randn(4), 0.1, 0, torch.qint8)
        for value, message in [
            (nested, "only strided, non-nested"),
            (quantized, "quantized tensors are not supported"),
        ]:
            with self.subTest(message=message):
                self._assert_capture_rejects(
                    nn.Identity(), (value,), clone_inputs, message
                )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_primitive_subclasses(self, clone_inputs):
        class Flag(enum.IntEnum):
            ON = 1

        class PairRegion(nn.Module):
            def forward(self, x, flag):
                return x

        self._assert_capture_rejects(
            PairRegion(),
            (torch.randn(2), Flag.ON),
            clone_inputs,
            r"args\[1\]: unsupported type",
        )

    @parametrize("clone_inputs", [False, True])
    def test_input_identity_shared_with_region_state(self, clone_inputs):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.payload = [1]

            def forward(self, payload):
                return torch.tensor(payload is self.payload)

        block = Block()
        self._assert_capture_rejects(
            block,
            (block.payload,),
            clone_inputs,
            r"args\[0\]: must not be region state",
        )

    @parametrize("clone_inputs", [False, True])
    def test_registered_dataclass_input_holding_region_state_is_rejected(
        self, clone_inputs
    ):
        @dataclass
        class Box:
            tensor: torch.Tensor

        torch.export.register_dataclass(Box)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buffer", torch.ones(2))
                self.box = Box(self.buffer)

            def forward(self, box, tensor):
                return torch.tensor(box.tensor is tensor)

        block = Block()
        self._assert_capture_rejects(
            block,
            (block.box, block.buffer),
            clone_inputs,
            r"args\[0\]: must not be region state",
        )

    @parametrize("clone_inputs", [False, True])
    def test_rejects_storage_shared_with_region_state(self, clone_inputs):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buffer", torch.arange(8.0))
                self.cache = {"scale": torch.ones(8)}

            def forward(self, x):
                return x + self.buffer * self.cache["scale"]

        for name, view in [
            ("buffer", lambda block: block.buffer.view_as(block.buffer)),
            ("attribute", lambda block: block.cache["scale"][:4]),
        ]:
            with self.subTest(state=name):
                block = Block()
                self._assert_capture_rejects(
                    block,
                    (view(block),),
                    clone_inputs,
                    r"args\[0\]: must not overlap memory with region state",
                )

    def test_all_alias_invocations_are_captured(self):
        class Aliased(nn.Module):
            def __init__(self):
                super().__init__()
                shared = PlainBlock()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x) + self.right(x + 1)

        model = Aliased()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(2, 8),))
        self.assertEqual(len(regions[0].captured_calls), 2)

    def test_duplicate_region_entries_share_one_capture_hook(self):
        block = nn.Identity()
        first = regional_aoti.RegionResult(
            name="first",
            module=block,
            config=regional_aoti.RegionConfig(),
        )
        second = regional_aoti.RegionResult(
            name="second",
            module=block,
            config=regional_aoti.RegionConfig(),
        )

        regional_aoti.capture_region_inputs(
            block, [first, second], (torch.randn(2, 8),)
        )

        self.assertEqual(len(first.captured_calls), 1)
        self.assertEqual(len(second.captured_calls), 1)


class RegionContractTest(TestCase):
    """All captured calls of a region must be able to share one artifact."""

    # --- Contract rules ----------------------------------------------------
    def _capture_two_calls(self, left_inputs, right_inputs, config=None):
        """Capture one shared region called with two input tuples."""

        class Block(nn.Module):
            def forward(self, *inputs):
                return torch.zeros(())

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared, config=config)

            def forward(self):
                self.left(*left_inputs)
                return self.right(*right_inputs)

        model = Model()
        (region,) = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, [region], ())
        return region

    def _assert_falls_back(self, region, pattern):
        self.assertEqual(region.status, regional_aoti.RegionStatus.FALLBACK)
        self.assertEqual(region.failure_stage, regional_aoti.RegionFailureStage.CAPTURE)
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), pattern)

    def test_matching_calls_share_one_contract(self):
        x, y = torch.ones(2, 3), torch.zeros(2, 3)
        region = self._capture_two_calls((x, 3, {"k": x}), (y, 3, {"k": y}))
        self.assertIsNone(region.status)
        self.assertIsNone(region.failure_stage)
        self.assertIsNone(region.error)
        self.assertEqual(len(region.captured_calls), 2)

    def test_fallback_keeps_captured_calls_and_is_reset_by_recapture(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Identity()
                regional_aoti.mark_region(self.block)

            def forward(self, x, y):
                self.block(x)
                return self.block(y)

        model = Model()
        (region,) = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, [region], (torch.ones(2), torch.ones(3))
        )
        self._assert_falls_back(region, "dimension 0 is 3")
        self.assertEqual(len(region.captured_calls), 2)

        regional_aoti.capture_region_inputs(
            model, [region], (torch.ones(2), torch.ones(2))
        )
        self.assertIsNone(region.status)
        self.assertIsNone(region.failure_stage)
        self.assertIsNone(region.error)

    def test_error_names_the_call_and_input_path(self):
        region = self._capture_two_calls(
            ({"x": torch.ones(2)},), ({"x": torch.ones(2, dtype=torch.float64)},)
        )
        self._assert_falls_back(
            region, r"call 2 input args\[0\]\['x'\]: dtype is torch.float64"
        )

    @parametrize(
        "left,right",
        [
            (3, 4),
            (1, 1.0),
            (1, True),
            ("a", "b"),
            (None, 0),
            (torch.float32, torch.int32),
        ],
    )
    def test_non_tensor_value_or_type_change_is_rejected(self, left, right):
        region = self._capture_two_calls((left,), (right,))
        self._assert_falls_back(region, "specialized as constants")

    def test_torch_size_value_change_is_rejected(self):
        region = self._capture_two_calls((torch.Size([2, 3]),), (torch.Size([3, 2]),))
        self._assert_falls_back(region, "specialized as constants")

    def test_nan_constant_matches_itself(self):
        region = self._capture_two_calls((float("nan"),), (float("nan"),))
        self.assertIsNone(region.error)

    @parametrize(
        "left,right",
        [
            ([torch.ones(1)], [torch.ones(1), torch.ones(1)]),
            ((torch.ones(1),), [torch.ones(1)]),
            ({"a": torch.ones(1)}, {"b": torch.ones(1)}),
        ],
    )
    def test_pytree_structure_change_is_rejected(self, left, right):
        region = self._capture_two_calls((left,), (right,))
        self._assert_falls_back(region, "argument pytree")

    def test_tensor_to_non_tensor_change_is_rejected(self):
        region = self._capture_two_calls((torch.ones(1),), (None,))
        self._assert_falls_back(region, "changes between tensor and non-tensor")

    def test_rank_change_is_rejected(self):
        region = self._capture_two_calls((torch.ones(2),), (torch.ones(2, 1),))
        self._assert_falls_back(region, "rank is 2; call 1 has 1")

    def test_repeated_tensor_in_every_call_is_accepted(self):
        x, y = torch.ones(2), torch.zeros(2)
        region = self._capture_two_calls((x, x), (y, y))
        self.assertIsNone(region.error)
        first, second = region.captured_calls
        self.assertIs(first[0][0], first[0][1])
        self.assertIs(second[0][0], second[0][1])

    def test_disjoint_views_and_separate_tensors_share_a_contract(self):
        x = torch.arange(8.0)
        region = self._capture_two_calls(
            (x[:4], x[4:]), (torch.zeros(4), torch.ones(4))
        )
        self.assertIsNone(region.error)

    # --- Tensors, constants and keyword order ------------------------------
    def test_requires_grad_change_is_rejected(self):
        class Block(nn.Module):
            def forward(self, x):
                return x + 1

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x) + self.right(x.detach())

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, 8, requires_grad=True),)
        )

        (region,) = regions
        self.assertEqual(
            (region.status, region.failure_stage),
            (
                regional_aoti.RegionStatus.FALLBACK,
                regional_aoti.RegionFailureStage.CAPTURE,
            ),
        )
        self.assertRegex(str(region.error), "requires_grad")

    def test_specialized_float_preserves_signed_zero(self):
        class ScaleRegion(nn.Module):
            def forward(self, x, scale):
                return x * scale

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = ScaleRegion()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x, 0.0) + self.right(x, -0.0)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.ones(1),))

        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "call 1 has 0.0")

    def test_contract_validation_exception_is_isolated_per_region(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Identity()
                self.second = nn.Identity()
                regional_aoti.mark_region(self.first)
                regional_aoti.mark_region(self.second)

            def forward(self, x):
                self.first(x)
                self.first(x[:1])
                return self.second(x)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.ones(2),))

        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "dimension 0")
        self.assertIsNone(regions[1].error)

    def test_dict_key_order_is_part_of_contract(self):
        class Block(nn.Module):
            def forward(self, values):
                return torch.tensor(next(iter(values.values())))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self):
                return self.left({"first": 1, "second": 2}) + self.right(
                    {"second": 2, "first": 1}
                )

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, ())

        self.assertEqual(
            (regions[0].status, regions[0].failure_stage),
            (
                regional_aoti.RegionStatus.FALLBACK,
                regional_aoti.RegionFailureStage.CAPTURE,
            ),
        )
        self.assertRegex(str(regions[0].error), "argument pytree")

    def test_stride_mismatch_is_rejected(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x) + self.right(x.t())

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(4, 4),))
        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "stride")

    @parametrize("shape", [(1, 4), (0, 4)])
    def test_ambiguous_contiguous_stride_is_rejected(self, shape):
        class Block(nn.Module):
            def forward(self, x):
                return x + x.stride(0)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x, y):
                return self.left(x) + self.right(y)

        x = torch.empty_strided(shape, (4, 1))
        y = torch.empty_strided(shape, (17, 1))
        self.assertTrue(x.is_contiguous())
        self.assertTrue(y.is_contiguous())
        model = Model()
        regions = regional_aoti._find_marked_regions(model)

        regional_aoti.capture_region_inputs(model, regions, (x, y))

        (region,) = regions
        self.assertEqual(
            (region.status, region.failure_stage),
            (
                regional_aoti.RegionStatus.FALLBACK,
                regional_aoti.RegionFailureStage.CAPTURE,
            ),
        )
        self.assertRegex(str(region.error), "stride")

    def test_tensor_alias_pattern_must_match_across_calls(self):
        class Block(nn.Module):
            def forward(self, x, y):
                return x + y if x is y else x - y

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x):
                return self.left(x, x) + self.right(x, x.clone())

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(3, 8),))
        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "identity relationships")

    def test_variadic_kwargs_insertion_order_is_part_of_contract(self):
        class Block(nn.Module):
            def forward(self, **inputs):
                return next(iter(inputs.values())).sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x, y):
                return self.left(x=x, y=y) + self.right(y=y, x=x)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )

        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "argument pytree")

    def test_positional_only_name_remains_variadic_keyword(self):
        class Block(nn.Module):
            def forward(self, value, /, **rest):
                return value + next(iter(rest.values()))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, value, x, y):
                return self.left(value, x=x, y=y) + self.right(value, y=y, x=x)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model,
            regions,
            (torch.ones(1), torch.ones(1), torch.ones(1)),
        )

        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "argument pytree")

    def test_keyword_order_at_the_call_site_is_accepted(self):
        class Block(nn.Module):
            def forward(self, *, x, y):
                return x + y

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(shared)

            def forward(self, x, y):
                return self.left(x=x, y=y) + self.right(y=y, x=x)

        model = Model()
        (region,) = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, [region], (torch.ones(2), torch.ones(2))
        )

        self.assertIsNone(region.error)

    # --- Dynamic shapes -----------------------------------------------------
    def test_dynamic_dimension_accepts_different_sizes(self):
        batch = torch.export.Dim("batch", min=1, max=8)
        region = self._capture_two_calls(
            (torch.ones(2, 3),),
            (torch.ones(5, 3),),
            config=RegionConfig(dynamic_shapes={"inputs": ({0: batch},)}),
        )
        self.assertIsNone(region.error)

    def test_real_positional_parameter_named_self_keeps_its_dynamic_spec(self):
        class Block(nn.Module):
            @staticmethod
            def forward(self, x):
                return self.sum() + x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"self": {0: batch}}
                    ),
                )

            def forward(self, x, y):
                return self.left(x, y) + self.right(x[:1], y)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )

        self.assertIsNone(regions[0].status)
        self.assertIsNone(regions[0].error)

    def test_variadic_dynamic_shape_contract(self):
        class VariadicBlock(nn.Module):
            def forward(self, *xs):
                return sum(x.sum() for x in xs)

        class AliasedVariadicModel(nn.Module):
            def __init__(self):
                super().__init__()
                shared = VariadicBlock()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"xs": ({0: batch}, None)}
                    ),
                )

            def forward(self, x, y):
                return self.left(x, y) + self.right(x[:1], y)

        model = AliasedVariadicModel()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )
        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    @parametrize("flat_spec", [False, True])
    def test_variadic_keyword_dynamic_shape_contract(self, flat_spec):
        class VariadicKeywordBlock(nn.Module):
            def forward(self, **inputs):
                return inputs["x"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = VariadicKeywordBlock()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                dynamic_shapes = (
                    {"x": {0: batch}} if flat_spec else {"inputs": {"x": {0: batch}}}
                )
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(dynamic_shapes=dynamic_shapes),
                )

            def forward(self, x):
                return self.left(x=x) + self.right(x=x[:1])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(3, 8),))
        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_variadic_keyword_spec_wins_over_positional_name_collision(self):
        class Block(nn.Module):
            def forward(self, value, /, **rest):
                return value + rest["value"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={
                            "value": None,
                            "rest": {"value": {0: batch}},
                        }
                    ),
                )

            def forward(self, x):
                return self.left(1, value=x) + self.right(1, value=x[:1])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(3, 8),))

        self.assertIsNone(regions[0].status)
        self.assertEqual(len(regions[0].captured_calls), 2)

    def test_variadic_keyword_named_for_group_uses_flat_spec(self):
        class Block(nn.Module):
            def forward(self, **inputs):
                return inputs["inputs"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"inputs": {0: batch}}
                    ),
                )

            def forward(self, x):
                return self.left(inputs=x) + self.right(inputs=x[:1])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(3, 8),))

        self.assertIsNone(regions[0].status)
        self.assertEqual(len(regions[0].captured_calls), 2)

    def test_custom_pytree_dynamic_shape_contract(self):
        @dataclass
        class Pair:
            dynamic: torch.Tensor
            static: torch.Tensor

        pytree.register_dataclass(Pair)

        class PairRegion(nn.Module):
            def forward(self, pair):
                return pair.dynamic.sum() + pair.static.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = PairRegion()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"pair": [{0: batch}, None]}
                    ),
                )

            def forward(self, x, y):
                return self.left(Pair(x, y)) + self.right(Pair(x[:1], y))

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )
        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_ordered_dict_dynamic_specs_align_by_key(self):
        class Block(nn.Module):
            def forward(self, values):
                return values["dynamic"].sum() + values["static"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={
                            "values": OrderedDict(
                                [("static", None), ("dynamic", {0: batch})]
                            )
                        }
                    ),
                )

            def forward(self, dynamic, static):
                values = OrderedDict(dynamic=dynamic, static=static)
                resized = OrderedDict(dynamic=dynamic[:1], static=static)
                return self.left(values) + self.right(resized)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_custom_pytree_all_static_spec(self):
        @dataclass
        class Pair:
            left: torch.Tensor
            right: torch.Tensor

        pytree.register_dataclass(Pair)

        class PairRegion(nn.Module):
            def forward(self, pair):
                return pair.left + pair.right

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = PairRegion()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"pair": [None, None]}
                    ),
                )

            def forward(self, x, y):
                return self.left(Pair(x, y)) + self.right(Pair(x, y))

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_nested_custom_pytree_all_static_spec(self):
        @dataclass
        class Nested:
            values: list[torch.Tensor]
            extra: torch.Tensor

        pytree.register_dataclass(Nested)

        class NestedRegion(nn.Module):
            def forward(self, value):
                return value.values[0] + value.values[1] + value.extra

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = NestedRegion()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"value": [[None, None], None]}
                    ),
                )

            def forward(self, x, y, z):
                value = Nested([x, y], z)
                return self.left(value) + self.right(value)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model,
            regions,
            (torch.randn(3, 8), torch.randn(3, 8), torch.randn(3, 8)),
        )

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_explicit_integer_dimension_is_enforced_on_first_call(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        block = Block()
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(dynamic_shapes={"x": {0: 5}}),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(block, [region], (torch.randn(4, 8),))
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "expected configured size 5")

    def test_first_call_dynamic_bound_is_validated(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        block = Block()
        batch = torch.export.Dim("batch", min=1, max=4)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(dynamic_shapes={"x": {0: batch}}),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(block, [region], (torch.randn(5, 8),))
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "maximum is 4")

    def test_bounded_auto_hint_accepts_varying_sizes(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                bounded_auto = copy.copy(torch.export.Dim.AUTO)
                bounded_auto.min = 2
                bounded_auto.max = 8
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"x": {0: bounded_auto}}
                    ),
                )

            def forward(self, x):
                return self.left(x) + self.right(x[:2])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(4, 8),))

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_bounded_dynamic_hint_accepts_varying_sizes(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                bounded_dynamic = copy.copy(torch.export.Dim.DYNAMIC)
                bounded_dynamic.min = 2
                bounded_dynamic.max = 8
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"x": {0: bounded_dynamic}}
                    ),
                )

            def forward(self, x):
                return self.left(x) + self.right(x[:2])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(4, 8),))

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_static_hint_rejects_varying_sizes(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"x": {0: torch.export.Dim.STATIC}}
                    ),
                )

            def forward(self, x):
                return self.left(x) + self.right(x[:2])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(model, regions, (torch.randn(4, 8),))

        self.assertIsInstance(regions[0].error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(regions[0].error), "expected static size 4")

    def test_contiguous_stride_changes_with_dynamic_inner_dimension(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                width = torch.export.Dim("width", min=2, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(dynamic_shapes={"x": {1: width}}),
                )

            def forward(self, x, y):
                return self.left(x) + self.right(y)

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, 3), torch.randn(2, 5))
        )
        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_shared_dynamic_dimension_relation_is_validated(self):
        class Block(nn.Module):
            def forward(self, x, y):
                return x.sum() + y.sum()

        block = Block()
        batch = torch.export.Dim("batch", min=1, max=8)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(
                dynamic_shapes={"x": {0: batch}, "y": {0: batch}}
            ),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(
            block, [region], (torch.randn(3, 8), torch.randn(4, 8))
        )
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "shared dynamic dimension")

    def test_distinct_dim_objects_with_same_name_share_one_symbol(self):
        class Block(nn.Module):
            def forward(self, x, y):
                return x.sum() + y.sum()

        block = Block()
        x_batch = torch.export.Dim("batch", min=1, max=8)
        y_batch = torch.export.Dim("batch", min=1, max=8)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(
                dynamic_shapes={"x": {0: x_batch}, "y": {0: y_batch}}
            ),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(
            block, [region], (torch.randn(3, 8), torch.randn(4, 8))
        )
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "shared dynamic dimension")

    def test_derived_dynamic_dimension_relation_is_validated(self):
        class Block(nn.Module):
            def forward(self, x, y):
                return x.sum() + y.sum()

        block = Block()
        batch = torch.export.Dim("batch", min=1, max=8)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(
                dynamic_shapes={"x": {0: batch}, "y": {0: 2 * batch}}
            ),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(
            block, [region], (torch.randn(3, 8), torch.randn(5, 8))
        )
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "derived dynamic dimension")

    def test_implicit_derived_root_relation_is_validated(self):
        class Block(nn.Module):
            def forward(self, x, y):
                return x.sum() + y.sum()

        block = Block()
        batch = torch.export.Dim("batch", min=1, max=8)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(
                dynamic_shapes={"x": {0: 2 * batch}, "y": {0: batch + 1}}
            ),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(
            block, [region], (torch.randn(6, 8), torch.randn(5, 8))
        )
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "shared dynamic dimension")

    def test_nonintegral_derived_root_is_rejected(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        block = Block()
        batch = torch.export.Dim("batch", min=1, max=8)
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(dynamic_shapes={"x": {0: 2 * batch}}),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(block, [region], (torch.randn(5, 8),))
        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "cannot satisfy derived")

    def test_non_affine_derived_dimension_is_rejected_explicitly(self):
        class Block(nn.Module):
            def forward(self, x):
                return x.sum()

        batch = torch.export.Dim("batch", min=1, max=8)

        class SquaredBatch:
            __name__ = "batch_squared"
            min = 1
            max = 64
            root = batch

            @staticmethod
            def fn(value):
                return value * value

        block = Block()
        regional_aoti.mark_region(
            block,
            config=regional_aoti.RegionConfig(dynamic_shapes={"x": {0: SquaredBatch}}),
        )
        (region,) = regional_aoti._find_marked_regions(block)
        regional_aoti.capture_region_inputs(block, [region], (torch.randn(4, 8),))

        self.assertIsInstance(region.error, regional_aoti.AOTIRegionCaptureError)
        self.assertRegex(str(region.error), "unsupported non-affine")

    def test_kwargs_insertion_order_does_not_change_dynamic_spec_mapping(self):
        class Block(nn.Module):
            def forward(self, *, x, y):
                return x.sum() + y.sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"x": {0: batch}, "y": None}
                    ),
                )

            def forward(self, x, y):
                return self.left(x=x, y=y) + self.right(y=y, x=x[:1])

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )
        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_dict_input_preserves_dynamic_spec_key_alignment(self):
        class Block(nn.Module):
            def forward(self, values):
                return values["z"].sum() + values["a"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"values": {"z": {0: batch}, "a": None}}
                    ),
                )

            def forward(self, x, y):
                values = {"z": x, "a": y}
                return self.left(values) + self.right({"z": x[:1], "a": y})

        model = Model()
        regions = regional_aoti._find_marked_regions(model)
        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(3, 8), torch.randn(3, 8))
        )

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_registered_mapping_uses_pytree_flatten_order_for_specs(self):
        class ReverseDict(dict):
            pass

        def flatten(values):
            keys = list(reversed(values))
            return [values[key] for key in keys], keys

        def flatten_with_keys(values):
            keys = list(reversed(values))
            return [(pytree.MappingKey(key), values[key]) for key in keys], keys

        pytree.register_pytree_node(
            ReverseDict,
            flatten,
            lambda values, keys: ReverseDict(zip(keys, values)),
            flatten_with_keys_fn=flatten_with_keys,
        )

        class Block(nn.Module):
            def forward(self, values):
                return values["z"].sum() + values["a"].sum()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                shared = Block()
                self.left = shared
                self.right = shared
                batch = torch.export.Dim("batch", min=1, max=8)
                regional_aoti.mark_region(
                    shared,
                    config=regional_aoti.RegionConfig(
                        dynamic_shapes={"values": {"z": {0: batch}, "a": None}}
                    ),
                )

            def forward(self, x, y):
                return self.left(ReverseDict(z=x, a=y)) + self.right(
                    ReverseDict(z=x[:1], a=y)
                )

        try:
            model = Model()
            regions = regional_aoti._find_marked_regions(model)
            regional_aoti.capture_region_inputs(
                model, regions, (torch.randn(3, 8), torch.randn(3, 8))
            )
        finally:
            pytree._deregister_pytree_node(ReverseDict)

        self.assertEqual(len(regions[0].captured_calls), 2)
        self.assertIsNone(regions[0].error)

    def test_static_registered_mapping_does_not_require_keyed_flattening(self):
        class PlainRegisteredDict(dict):
            pass

        pytree.register_pytree_node(
            PlainRegisteredDict,
            lambda value: (list(value.values()), list(value)),
            lambda values, keys: PlainRegisteredDict(zip(keys, values)),
        )

        class Block(nn.Module):
            def forward(self, values):
                return values["x"].sum()

        block = Block()
        regional_aoti.mark_region(block)
        (region,) = regional_aoti._find_marked_regions(block)
        try:
            regional_aoti.capture_region_inputs(
                block,
                [region],
                (PlainRegisteredDict(x=torch.ones(1)),),
            )
        finally:
            pytree._deregister_pytree_node(PlainRegisteredDict)

        self.assertIsNone(region.status)
        self.assertIsNone(region.error)


class RegionCaptureCUDATest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_region_replacing_its_state_does_not_reject_new_inputs(self, device):
        # The caching allocator hands a freed block's address to the next
        # allocation of the same size.
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.scratch = torch.zeros(2048, device=device)

            def forward(self, x):
                self.scratch = torch.zeros(2048, device=device)
                return x

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()
                regional_aoti.mark_region(self.block)

            def forward(self, x):
                self.block(x)
                return self.block(torch.zeros(2048, device=device))

        model = Model()
        regions = regional_aoti._find_marked_regions(model)

        regional_aoti.capture_region_inputs(
            model, regions, (torch.randn(2, device=device),)
        )

        self.assertEqual(len(regions[0].captured_calls), 2)

    def _capture_aligned_then(self, device, second_start):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Identity()
                regional_aoti.mark_region(self.block)

            def forward(self, first, second):
                self.block(first)
                return self.block(second)

        model = Model()
        (region,) = regional_aoti._find_marked_regions(model)
        buffer = torch.zeros(16, device=device)
        regional_aoti.capture_region_inputs(
            model, [region], (buffer[:8], buffer[second_start : second_start + 8])
        )
        return region

    def test_misaligned_call_after_aligned_call_is_rejected(self, device):
        region = self._capture_aligned_then(device, second_start=1)
        self.assertEqual(region.status, regional_aoti.RegionStatus.FALLBACK)
        self.assertRegex(str(region.error), "call 2 input args.0.: is not 16-byte")

    def test_aligned_call_with_different_offset_is_accepted(self, device):
        region = self._capture_aligned_then(device, second_start=4)
        self.assertIsNone(region.error)


instantiate_parametrized_tests(RegionCaptureTest)
instantiate_parametrized_tests(RegionContractTest)
instantiate_device_type_tests(RegionCaptureCUDATest, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
