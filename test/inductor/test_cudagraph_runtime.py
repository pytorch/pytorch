# Owner(s): ["module: inductor"]

import ast
import cProfile
import ctypes
import dataclasses
import gc
import os
import struct
import subprocess
import sys
import threading
import time
import unittest
import weakref
from copy import deepcopy
from itertools import pairwise
from types import SimpleNamespace
from unittest import mock

import torch
from torch._custom_class_base import CustomClassBase
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.cudagraph_runtime import (
    _build_variant,
    _capture,
    _Installation,
    _key,
    _memory_usage,
    _metadata,
    _placeholder_inputs,
    _pointer_fields,
    _preserve_triton_modules,
    _Range,
    _RangeIndex,
    _scalar_bytes,
    CaptureDeclined,
    dependency_masks,
    reset_cudagraph_runtime,
    RuntimeGraphPolicy,
)
from torch.cuda._host_trace_memory_plan import MemoryUsage, plan_steps
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FP8, tf32_enabled
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._triton import has_triton_package


class _RuntimeLayerName(CustomClassBase):
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _RuntimeLayerName) and self.value == other.value

    def __hash__(self):
        return 0

    def __fx_repr__(self):
        return (
            f"_RuntimeLayerName({self.value!r})",
            {"_RuntimeLayerName": _RuntimeLayerName},
        )


@instantiate_parametrized_tests
class TestCapturePlanning(TestCase):
    hw_classification = HardwareClassification.CPU

    @parametrize("hoist", [False, True])
    @parametrize("hash_collision", [False, True])
    def test_input_key_constant_opaque_value(self, hoist, hash_collision):
        from torch._custom_class_base import CustomClassBase
        from torch._library.opaque_object import (
            register_custom_class,
            unregister_custom_class,
        )

        class LayerName(CustomClassBase):
            def __init__(self, value):
                self.value = value

            def __eq__(self, other):
                return isinstance(other, LayerName) and self.value == other.value

            def __hash__(self):
                return 0 if hash_collision else hash(self.value)

            def __fx_repr__(self):
                return (f"LayerName({self.value!r})", {"LayerName": LayerName})

        register_custom_class(LayerName, typ="constant", hoist=hoist)
        self.addCleanup(unregister_custom_class, LayerName)
        first = LayerName("layer.0")
        first_key = _key([1, first, None])
        second_key = _key([1, LayerName("layer.1"), None])
        self.assertEqual(first_key, _key([1, LayerName("layer.0"), None]))
        self.assertNotEqual(first_key, second_key)
        lookup = {first_key: "first", second_key: "second"}
        self.assertEqual(lookup[_key([1, LayerName("layer.0"), None])], "first")
        self.assertEqual(lookup[_key([1, LayerName("layer.1"), None])], "second")
        self.assertIs(_placeholder_inputs([first])[0], first)

    @parametrize("registered", [False, True])
    def test_input_key_rejects_stateful_opaque_value(self, registered):
        from torch._custom_class_base import CustomClassBase
        from torch._library.opaque_object import (
            register_custom_class,
            unregister_custom_class,
        )

        class Stateful(CustomClassBase):
            pass

        if registered:
            register_custom_class(Stateful, typ="symbolic")
            self.addCleanup(unregister_custom_class, Stateful)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([Stateful()])

    @parametrize("base", [torch.Tensor, torch.nn.Parameter])
    def test_input_key_rejects_opaque_tensor_subclass(self, base):
        from torch._library.opaque_object import (
            register_custom_class,
            unregister_custom_class,
        )

        class OpaqueTensor(base):
            @property
            def dtype(self):
                raise AssertionError("Unsupported tensor metadata must not execute")

            def __eq__(self, other):
                return self is other

            def __hash__(self):
                return id(self)

            def __fx_repr__(self):
                return ("OpaqueTensor()", {"OpaqueTensor": OpaqueTensor})

        register_custom_class(OpaqueTensor, typ="constant", hoist=True)
        self.addCleanup(unregister_custom_class, OpaqueTensor)
        value = torch.Tensor._make_subclass(OpaqueTensor, torch.tensor(1.25), False)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([value])

    @parametrize("requires_grad", [False, True])
    def test_input_key_parameter_subclass(self, requires_grad):
        class ScaleParameter(torch.nn.Parameter):
            pass

        value = ScaleParameter(torch.tensor(1.25), requires_grad=requires_grad)
        plain = torch.nn.Parameter(value.detach().clone(), requires_grad=requires_grad)
        key = _key([value, value])
        self.assertEqual(key, _key([plain, plain]))
        value.data.fill_(2.5)
        self.assertNotEqual(key, _key([value, value]))

    @parametrize(
        "attribute",
        [
            "__torch_function__",
            "__torch_dispatch__",
            "__getattribute__",
            "__getattr__",
            "dtype",
            "device",
            "size",
            "stride",
            "storage_offset",
            "untyped_storage",
        ],
    )
    def test_input_key_rejects_parameter_overrides(self, attribute):
        def unsupported(*args, **kwargs):
            raise AssertionError(
                "Parameter overrides must not execute while building a key"
            )

        override = unsupported
        if attribute in ("__torch_function__", "__torch_dispatch__"):
            override = classmethod(unsupported)
        elif attribute in ("dtype", "device"):
            override = property(unsupported)
        cls = type("CustomParameter", (torch.nn.Parameter,), {attribute: override})
        value = torch.Tensor._make_subclass(cls, torch.tensor(1.25), False)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([value])

    def test_input_key_rechecks_parameter_type(self):
        class ScaleParameter(torch.nn.Parameter):
            pass

        value = ScaleParameter(torch.tensor(1.25), requires_grad=False)
        _key([value])
        with mock.patch.object(ScaleParameter, "size", lambda self: ()):
            with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
                _key([value])
        _key([value])

    @parametrize("attribute", ["dtype", "size"])
    def test_input_key_rejects_parameter_descriptors(self, attribute):
        accesses = []

        class Metadata:
            def __get__(self, instance, owner):
                accesses.append(instance)
                if instance is None:
                    return getattr(torch.nn.Parameter, attribute)
                raise AssertionError("Parameter metadata descriptor must not execute")

        cls = type("CustomParameter", (torch.nn.Parameter,), {attribute: Metadata()})
        value = torch.Tensor._make_subclass(cls, torch.tensor(1.25), False)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([value])
        self.assertEqual(accesses, [])

    @parametrize("attribute", ["__torch_function__", "__torch_dispatch__", "size"])
    def test_input_key_rejects_parameter_instance_overrides(self, attribute):
        class ScaleParameter(torch.nn.Parameter):
            pass

        def unsupported(*args, **kwargs):
            raise AssertionError("Parameter instance override must not execute")

        first = ScaleParameter(torch.tensor(1.25), requires_grad=False)
        second = ScaleParameter(torch.tensor(1.25), requires_grad=False)
        setattr(second, attribute, unsupported)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([first, second])

    def test_input_key_rejects_parameter_metaclass(self):
        class ParameterMeta(type(torch.nn.Parameter)):
            pass

        class ScaleParameter(torch.nn.Parameter, metaclass=ParameterMeta):
            pass

        value = ScaleParameter(torch.tensor(1.25), requires_grad=False)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([value])

    def test_input_key_does_not_retain_parameter_type(self):
        class ScaleParameter(torch.nn.Parameter):
            pass

        value = ScaleParameter(torch.tensor(1.25), requires_grad=False)
        reference = weakref.ref(ScaleParameter)
        key = _key([value])
        del value, ScaleParameter
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(len(key[0]), 1)

    @parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
    def test_indirect_pointer_environment(self, value, expected):
        env = os.environ.copy()
        env.pop("TORCHINDUCTOR_CUDAGRAPH_RUNTIME_INDIRECT_POINTERS", None)
        if value is not None:
            env["TORCHINDUCTOR_CUDAGRAPH_RUNTIME_INDIRECT_POINTERS"] = value
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from torch._inductor import config; print(int(config.triton.cudagraph_runtime_indirect_pointers))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), str(int(expected)))

    def test_indirect_policy_survives_config_scope(self):
        from torch._inductor.output_code import _active_cudagraph_policy

        with config.patch(
            {
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_indirect_pointers": True,
            }
        ):
            policy = _active_cudagraph_policy()
        runner = policy.cudagraphify(lambda args: (), (), (), device_index=0)
        self.assertTrue(runner.indirect_pointers)
        ordinary = RuntimeGraphPolicy().cudagraphify(
            lambda args: (), (), (), device_index=0
        )
        self.assertFalse(ordinary.indirect_pointers)

    def test_indirect_dependency_is_optional(self):
        from torch._inductor.runtime.cudagraph_indirect import HostCopyRecorder

        with mock.patch.dict(sys.modules, {"cupti": None}):
            RuntimeGraphPolicy().cudagraphify(lambda args: (), (), (), device_index=0)
            with self.assertRaisesRegex(CaptureDeclined, "optional cupti-python"):
                with HostCopyRecorder(1):
                    pass

    def indirect_capture_pair(self, captured, offset=0):
        from torch._inductor.runtime.cudagraph_indirect import HostCopy

        result = []
        for shift in (0, 256):
            image = bytes(offset) + struct.pack("<QQ", 0x10004 + shift, 17)
            copy = HostCopy(0x70000 + shift * 3, 0x90000, len(image), image, 7, True)
            nodes = []
            if captured:
                nodes = [
                    {
                        "kind": "memcpy",
                        "copy_kind": 1,
                        "dependencies": [],
                        "src": copy.source,
                        "dst": copy.destination,
                        "bytes": copy.size,
                    }
                ]
            result.append(
                SimpleNamespace(
                    ranges=(_Range(0x10000 + shift, 512),),
                    nodes=nodes,
                    host_copies=(copy,),
                )
            )
        return result

    @parametrize("captured", [False, True])
    @parametrize("offset", [0, 4])
    def test_indirect_pointer_discovery(self, captured, offset):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(captured, offset)
        (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
        self.assertEqual(copy.node, 0 if captured else None)
        self.assertEqual(copy.fields, ((offset, 0, 4),))
        self.assertEqual(copy.image, first.host_copies[0].image)

    def test_indirect_captured_sources_follow_dependencies(self):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(True)
        for capture in (first, second):
            copy = capture.host_copies[0]
            last = dataclasses.replace(copy, image=bytes(8) + copy.image[:8])
            capture.host_copies = copy, last
            node = capture.nodes[0]
            capture.nodes = [dict(node, dependencies=[1]), dict(node, dependencies=[])]
        updates = indirect_copies(first, second, _RangeIndex(first.ranges))
        self.assertEqual(
            [(x.node, x.fields) for x in updates],
            [(1, ((0, 0, 4),)), (0, ((8, 0, 4),))],
        )

    def test_indirect_captured_staging_source(self):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(True)
        for capture in (first, second):
            capture.nodes[0]["src"] = 0xA0000
        (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
        self.assertEqual(copy.fields, ((0, 0, 4),))

    @parametrize("captured", [False, True])
    def test_indirect_pointer_table_multiple_allocations(self, captured):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(captured)
        for capture, shift in ((first, 0), (second, 256)):
            capture.ranges += (_Range(0x20000 + shift, 512),)
            image = struct.pack(
                "<QQQQQ", 0x10004 + shift, 0x20018 + shift, 0x10004 + shift, 17, 0
            )
            capture.host_copies = (
                dataclasses.replace(
                    capture.host_copies[0], size=len(image), image=image
                ),
            )
            if captured:
                capture.nodes[0]["bytes"] = len(image)
        (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
        self.assertEqual(copy.fields, ((0, 0, 4), (8, 1, 24), (16, 0, 4)))
        self.assertEqual(copy.image, first.host_copies[0].image)

    @parametrize("captured", [False, True])
    def test_indirect_pointer_allocation_change_declines(self, captured):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(captured)
        first.ranges += (_Range(0x20000, 512),)
        second.ranges += (_Range(0x20100, 512),)
        second.host_copies = (
            dataclasses.replace(
                second.host_copies[0], image=struct.pack("<QQ", 0x20104, 17)
            ),
        )
        with self.assertRaisesRegex(CaptureDeclined, "pointer|allocation|offset"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    @parametrize("captured", [False, True])
    def test_indirect_pointer_offset_change_declines(self, captured):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(captured)
        second.host_copies = (
            dataclasses.replace(
                second.host_copies[0], image=struct.pack("<QQ", 0x10108, 17)
            ),
        )
        with self.assertRaisesRegex(CaptureDeclined, "interior offset changed"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    @parametrize("before_start", [False, True])
    def test_eager_indirect_placeholder_destination_declines(self, before_start):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(False)
        for capture in (first, second):
            destination = (
                capture.ranges[0].address - 8
                if before_start
                else capture.ranges[0].address
            )
            capture.host_copies = (
                dataclasses.replace(capture.host_copies[0], destination=destination),
            )
        with self.assertRaisesRegex(CaptureDeclined, "aliased placeholder"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    def test_eager_indirect_requires_ordering(self):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(False)
        second.host_copies = (
            dataclasses.replace(second.host_copies[0], ordered=False),
        )
        with self.assertRaisesRegex(CaptureDeclined, "not ordered"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    def test_indirect_captured_copy_cannot_be_misclassified_as_eager(self):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(False)
        first.host_copies = (dataclasses.replace(first.host_copies[0], captured=True),)
        with self.assertRaisesRegex(CaptureDeclined, "missing its memcpy node"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    def test_indirect_ignores_unrelated_eager_initialization(self):
        from torch._inductor.runtime.cudagraph_indirect import HostCopy, indirect_copies

        first, second = self.indirect_capture_pair(False)
        first.host_copies = (
            HostCopy(1, 0x80000, 16, bytes(16), 7, True),
        ) + first.host_copies
        (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
        self.assertEqual(copy.fields, ((0, 0, 4),))

    @parametrize("offset", [0, 4, 8])
    def test_indirect_later_eager_write(self, offset):
        from torch._inductor.runtime.cudagraph_indirect import HostCopy, indirect_copies

        first, second = self.indirect_capture_pair(False)
        for capture in (first, second):
            original = capture.host_copies[0]
            overwrite = HostCopy(
                0x80000, original.destination + offset, 4, bytes(4), 7, True, False
            )
            capture.host_copies += (overwrite,)
        if offset < 8:
            with self.assertRaisesRegex(CaptureDeclined, "overwritten"):
                indirect_copies(first, second, _RangeIndex(first.ranges))
        else:
            (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
            self.assertEqual(copy.fields, ((0, 0, 4),))

    @parametrize("captured", [False, True])
    @parametrize("rng_only", [False, True])
    def test_indirect_rng_addresses(self, captured, rng_only):
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        first, second = self.indirect_capture_pair(captured)
        rng = ((0xA0000, 0xB0000),)
        for capture, pointer in ((first, rng[0][0]), (second, rng[0][1])):
            copy = capture.host_copies[0]
            image = (b"" if rng_only else copy.image) + struct.pack("<Q", pointer)
            capture.host_copies = (
                dataclasses.replace(copy, size=len(image), image=image),
            )
            if captured:
                capture.nodes[0]["bytes"] = len(image)
        (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges), rng)
        expected = (
            ((0, -1, rng[0][0]),) if rng_only else ((0, 0, 4), (16, -1, rng[0][0]))
        )
        self.assertEqual(copy.fields, expected)

    @parametrize("driver", [False, True])
    def test_indirect_snapshot_survives_host_reuse(self, driver):
        from torch._inductor.runtime.cudagraph_indirect import (
            _DriverCopy,
            _RuntimeCopy,
            HostCopyRecorder,
        )

        storage = ctypes.create_string_buffer(struct.pack("<QQ", 0x10004, 17))
        if driver:
            params = _DriverCopy(0x90000, ctypes.addressof(storage), 16, 7)
        else:
            params = _RuntimeCopy(0x90000, ctypes.addressof(storage), 16, 1, 7)
        recorder = HostCopyRecorder(7)
        operation = "driver_async" if driver else "runtime_async"
        copy = recorder._snapshot(operation, ctypes.addressof(params))
        ctypes.memmove(storage, struct.pack("<QQ", 0x10104, 18), 16)
        self.assertEqual(copy.image, struct.pack("<QQ", 0x10004, 17))

    @parametrize("captured", [False, True])
    @parametrize("status", [0, 1])
    def test_indirect_nested_memcpy_callbacks(self, captured, status):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            _DriverCopy,
            _RuntimeCopy,
            HostCopyRecorder,
        )

        image = struct.pack("<QQ", 0x10004, 17)
        storage = ctypes.create_string_buffer(image)
        source = ctypes.addressof(storage)
        outer = _RuntimeCopy(0x90000, source, len(image), 1, 7)
        nested = _DriverCopy(0x90000, source, len(image), 7)
        later = _DriverCopy(0xA0000, source, len(image), 7)
        recorder = HostCopyRecorder(7)
        recorder._operations = {(1, 2): "runtime_async", (3, 4): "driver_async"}
        success, result = ctypes.c_int(0), ctypes.c_int(status)
        cuda_success = runtime.cudaError_t.cudaSuccess

        def callback(domain, cbid, params, correlation, site, result):
            recorder._callback(
                None,
                domain,
                cbid,
                SimpleNamespace(
                    callback_site=site,
                    correlation_id=correlation,
                    function_params=ctypes.addressof(params),
                    function_return_value=ctypes.addressof(result),
                ),
            )

        with (
            mock.patch.object(
                runtime,
                "cudaStreamIsCapturing",
                return_value=(cuda_success, int(captured)),
            ),
            mock.patch.object(
                runtime,
                "cudaEventCreateWithFlags",
                side_effect=[
                    (cuda_success, 17),
                    (cuda_success, 19),
                    (cuda_success, 23),
                ],
            ),
            mock.patch.object(runtime, "cudaEventRecord", return_value=(cuda_success,)),
            mock.patch.object(
                runtime, "cudaEventSynchronize", return_value=(cuda_success,)
            ),
            mock.patch.object(
                runtime, "cudaEventDestroy", return_value=(cuda_success,)
            ),
        ):
            callback(1, 2, outer, 11, 0, result)
            callback(3, 4, nested, 13, 0, result)
            callback(3, 4, nested, 13, 1, result)
            callback(1, 2, outer, 11, 1, result)
            callback(3, 4, later, 15, 0, success)
            callback(3, 4, later, 15, 1, success)
            recorder.__exit__(None, None, None)

        self.assertIsNone(recorder._error)
        self.assertEqual(
            [copy.destination for copy in recorder.records],
            ([0x90000] if status == 0 else []) + [0xA0000],
        )
        for copy in recorder.records:
            self.assertEqual((copy.source, copy.size, copy.image), (source, 16, image))
            self.assertEqual(copy.captured, captured)
            self.assertTrue(copy.ordered)

    @parametrize("ordering", ["stream_sync", "event_sync", "stream_wait"])
    def test_indirect_side_stream_ordering(self, ordering):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopy,
            HostCopyRecorder,
        )

        recorder = HostCopyRecorder(7)
        recorder._complete(
            "runtime_async",
            HostCopy(1, 2, 8, bytes(8), 9, captured=False, completion=13),
        )
        if ordering == "stream_sync":
            recorder._complete(ordering, (9,))
        else:
            recorder._complete("event_record", (11, 9))
            recorder._complete(ordering, (11,) if ordering == "event_sync" else (7, 11))
        with mock.patch.object(
            runtime,
            "cudaEventSynchronize",
            return_value=(runtime.cudaError_t.cudaSuccess,),
        ) as complete:
            recorder.__exit__(None, None, None)
        self.assertEqual(complete.call_count, int(ordering == "stream_wait"))
        self.assertTrue(recorder.records[0].ordered)

    @parametrize(
        "ordering", ["device_sync", "stream_sync", "event_sync", "stream_wait"]
    )
    def test_indirect_upload_requires_matching_stream_order(self, ordering):
        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopyRecorder,
            indirect_copies,
        )

        first, second = self.indirect_capture_pair(False)
        for capture in (first, second):
            recorder = HostCopyRecorder(7)
            copy = dataclasses.replace(
                capture.host_copies[0], stream=9, ordered=False, captured=False
            )
            recorder._complete("runtime_async", copy)
            if ordering == "device_sync":
                recorder._complete(ordering, ())
            elif ordering == "stream_sync":
                recorder._complete(ordering, (11,))
            elif ordering == "event_sync":
                recorder._complete("event_record", (13, 11))
                recorder._complete(ordering, (13,))
            else:
                recorder._complete("event_record", (13, 9))
                recorder._complete(ordering, (11, 13))
            recorder.__exit__(None, None, None)
            capture.host_copies = recorder.records
            self.assertEqual(recorder.records[0].ordered, ordering == "device_sync")

        if ordering == "device_sync":
            (copy,) = indirect_copies(first, second, _RangeIndex(first.ranges))
            self.assertEqual(copy.fields, ((0, 0, 4),))
        else:
            with self.assertRaisesRegex(CaptureDeclined, "not ordered"):
                indirect_copies(first, second, _RangeIndex(first.ranges))

    @parametrize("ordering", ["event_sync", "stream_wait"])
    def test_indirect_event_does_not_order_later_upload(self, ordering):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopyRecorder,
            indirect_copies,
        )

        first, second = self.indirect_capture_pair(False)
        for capture in (first, second):
            recorder = HostCopyRecorder(7)
            copy = dataclasses.replace(
                capture.host_copies[0],
                stream=9,
                ordered=False,
                captured=False,
                completion=17,
            )
            recorder._complete("runtime_async", copy)
            recorder._complete("event_record", (13, 9))
            recorder._complete(
                "runtime_async", dataclasses.replace(copy, destination=0xB0000)
            )
            recorder._complete(ordering, (13,) if ordering == "event_sync" else (7, 13))
            with mock.patch.object(
                runtime,
                "cudaEventSynchronize",
                return_value=(runtime.cudaError_t.cudaSuccess,),
            ) as complete:
                recorder.__exit__(None, None, None)
            self.assertEqual(complete.call_count, int(ordering == "stream_wait"))
            self.assertEqual([copy.ordered for copy in recorder.records], [True, False])
            capture.host_copies = recorder.records

        with self.assertRaisesRegex(CaptureDeclined, "not ordered"):
            indirect_copies(first, second, _RangeIndex(first.ranges))

    @parametrize("wait_before_rerecord", [False, True])
    def test_indirect_event_rerecording(self, wait_before_rerecord):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopy,
            HostCopyRecorder,
        )

        recorder = HostCopyRecorder(7)
        copy = HostCopy(1, 2, 8, bytes(8), 9, captured=False, completion=17)
        recorder._complete("runtime_async", copy)
        recorder._complete("event_record", (13, 9))
        if wait_before_rerecord:
            recorder._complete("stream_wait", (7, 13))
        recorder._complete(
            "runtime_async", dataclasses.replace(copy, destination=3, completion=19)
        )
        recorder._complete("event_record", (13, 9))
        if not wait_before_rerecord:
            recorder._complete("stream_wait", (7, 13))
        with mock.patch.object(
            runtime,
            "cudaEventSynchronize",
            return_value=(runtime.cudaError_t.cudaSuccess,),
        ) as complete:
            recorder.__exit__(None, None, None)
        self.assertEqual(
            [call.args for call in complete.call_args_list],
            [(17,)] if wait_before_rerecord else [(17,), (19,)],
        )
        self.assertEqual(
            [copy.ordered for copy in recorder.records],
            [True, not wait_before_rerecord],
        )

    @parametrize("join_later_upload", [False, True])
    def test_indirect_transitive_stream_ordering(self, join_later_upload):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopy,
            HostCopyRecorder,
        )

        recorder = HostCopyRecorder(7)
        copy = HostCopy(1, 2, 8, bytes(8), 9, captured=False, completion=17)
        recorder._complete("runtime_async", copy)
        recorder._complete("event_record", (13, 9))
        recorder._complete("stream_wait", (11, 13))
        recorder._complete(
            "runtime_async", dataclasses.replace(copy, destination=3, completion=19)
        )
        recorder._complete("event_record", (13, 9))
        if join_later_upload:
            recorder._complete("stream_wait", (11, 13))
        recorder._complete("event_record", (15, 11))
        recorder._complete("stream_wait", (7, 15))
        with mock.patch.object(
            runtime,
            "cudaEventSynchronize",
            return_value=(runtime.cudaError_t.cudaSuccess,),
        ) as complete:
            recorder.__exit__(None, None, None)
        self.assertEqual(
            [call.args for call in complete.call_args_list],
            [(17,), (19,)] if join_later_upload else [(17,)],
        )
        self.assertEqual(
            [copy.ordered for copy in recorder.records], [True, join_later_upload]
        )

    @parametrize("capture_failed", [False, True])
    def test_indirect_capture_exit_releases_completion_events(self, capture_failed):
        from cuda.bindings import runtime

        from torch._inductor.runtime.cudagraph_indirect import (
            HostCopy,
            HostCopyRecorder,
        )

        recorder = HostCopyRecorder(7)
        recorder._complete(
            "runtime_async",
            HostCopy(1, 2, 8, bytes(8), 7, captured=False, completion=17),
        )
        recorder._fences.append(17)
        calls = mock.Mock()
        calls.wait.return_value = calls.destroy.return_value = (
            runtime.cudaError_t.cudaSuccess,
        )
        with (
            mock.patch.object(runtime, "cudaEventSynchronize", calls.wait),
            mock.patch.object(runtime, "cudaEventDestroy", calls.destroy),
        ):
            error = RuntimeError("capture failed") if capture_failed else None
            recorder.__exit__(type(error) if capture_failed else None, error, None)
        self.assertEqual(
            [(call[0], call.args) for call in calls.mock_calls],
            [("destroy", (17,))]
            if capture_failed
            else [("wait", (17,)), ("destroy", (17,))],
        )
        self.assertEqual(recorder._fences, [])

    @parametrize("operation", ["stream_sync", "event_sync"])
    @parametrize("status", [0, 600])
    def test_indirect_completion_query_result(self, operation, status):
        from torch._inductor.runtime.cudagraph_indirect import (
            _Handles,
            HostCopy,
            HostCopyRecorder,
        )

        recorder = HostCopyRecorder(7)
        recorder._complete(
            "runtime_async", HostCopy(1, 2, 8, bytes(8), 9, captured=False)
        )
        recorder._complete("event_record", (13, 9))
        recorder._operations[1, 2] = operation
        params = _Handles(9 if operation == "stream_sync" else 13, 0)
        result = ctypes.c_int(status)
        data = SimpleNamespace(
            callback_site=0,
            correlation_id=11,
            function_params=ctypes.addressof(params),
            function_return_value=ctypes.addressof(result),
        )
        recorder._callback(None, 1, 2, data)
        data.callback_site = 1
        recorder._callback(None, 1, 2, data)
        recorder.__exit__(None, None, None)
        self.assertIsNone(recorder._error)
        self.assertEqual(recorder.records[0].ordered, status == 0)

    @parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
    def test_runtime_strict_environment(self, value, expected):
        env = os.environ.copy()
        env.pop("TORCHINDUCTOR_CUDAGRAPH_RUNTIME_STRICT", None)
        if value is not None:
            env["TORCHINDUCTOR_CUDAGRAPH_RUNTIME_STRICT"] = value
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; from torch._inductor import config; "
                "print(int(config.triton.cudagraph_runtime_strict))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), str(int(expected)))

    @parametrize("runtime", [False, True])
    @parametrize("skip_parent", [False, True])
    @parametrize("symbolic", [False, True])
    @parametrize("existing_skip", [False, True])
    def test_symbolic_parent_exclusion(
        self, runtime, skip_parent, symbolic, existing_skip
    ):
        import sympy

        from torch._inductor.dependencies import ReadWrites
        from torch._inductor.scheduler import Scheduler
        from torch._inductor.virtualized import V
        from torch.utils._ordered_set import OrderedSet

        symbols = OrderedSet([sympy.Symbol("s0")]) if symbolic else OrderedSet()
        scheduler = mock.Mock(name_to_buf={}, mutation_real_name={})
        scheduler.get_name_to_nodes.return_value = {}
        scheduler.get_graph_partition_symbol_inputs.side_effect = [
            symbols,
            OrderedSet(),
        ]
        graph = mock.Mock(constants={})
        graph.get_output_names.return_value = []
        node = mock.Mock(
            outputs_by_name={},
            read_writes=ReadWrites(OrderedSet(), OrderedSet(), OrderedSet()),
            last_usage=OrderedSet(),
        )
        node.get_outputs.return_value = []
        with (
            config.patch(
                {
                    "triton.cudagraph_runtime": runtime,
                    "triton.cudagraph_skip_symbolic_parents": skip_parent,
                }
            ),
            V.set_graph_handler(graph),
        ):
            signatures = Scheduler.get_graph_partition_signature(
                scheduler, [[node], [node]], [False, existing_skip]
            )
        exclude_parent = skip_parent and symbolic
        self.assertEqual(
            [signature.skip_cudagraph for signature in signatures],
            [exclude_parent, exclude_parent or existing_skip],
        )
        self.assertEqual(
            [signature.symbol_inputs for signature in signatures],
            [OrderedSet(), symbols],
        )

    @parametrize("runtime", [False, True])
    @parametrize(
        "kind",
        [
            "unused",
            "kernel",
            "allocation",
            "offset",
            "assertion",
            "alias",
            "output",
            "no_tensor",
            "augmented",
            "delete",
        ],
    )
    def test_partition_symbol_liveness(self, runtime, kind):
        import operator

        import sympy

        from torch._inductor import ir
        from torch._inductor.codegen.wrapper import SubgraphPythonWrapperCodegen
        from torch._inductor.utils import IndentedBuffer
        from torch.utils._ordered_set import OrderedSet

        symbol = sympy.Symbol("s0")
        inputs = {} if kind == "no_tensor" else {"x": mock.Mock(spec=ir.InputBuffer)}
        wrapper = SubgraphPythonWrapperCodegen.__new__(SubgraphPythonWrapperCodegen)
        wrapper.partition_signatures = ir.GraphPartitionSignature(
            symbol_inputs=OrderedSet([symbol]),
            input_nodes=inputs,
            output_nodes=[],
            input_deallocation=dict.fromkeys(inputs, True),
            skip_cudagraph=False,
            constant_names=[],
        )
        wrapper.prefix = IndentedBuffer()
        wrapper.wrapper_call = IndentedBuffer()
        wrapper.prefix.writeline("def partition(args):")
        bodies = {
            "unused": "return x + 1  # s0 is unused",
            "kernel": "return launch(x, s0)",
            "allocation": "return x + torch.ones(s0)",
            "offset": "return x[s0:]",
            "assertion": "return x",
            "alias": "return x + offset",
            "output": "return x, s0",
            "no_tensor": "return 7",
            "augmented": "s0 += 1\nreturn x",
            "delete": "del s0\nreturn x",
        }
        with config.patch({"triton.cudagraph_runtime": runtime}):
            with wrapper.prefix.indent():
                wrapper.write_args(wrapper.get_graph_input_names())
                wrapper.prefix.writeline("s0 = s0")
                if kind == "assertion":
                    wrapper.prefix.writeline("torch._check(x.numel() == s0)")
                if kind == "alias":
                    wrapper.prefix.writeline("offset = s0")
            wrapper.wrapper_call.splice(bodies[kind])
            wrapper.finalize_prefix()
        retained = kind not in ("unused", "no_tensor") or not runtime
        self.assertEqual(
            wrapper.partition_signatures.symbol_inputs,
            OrderedSet([symbol] if retained else []),
        )
        source = IndentedBuffer()
        source.splice(wrapper.prefix)
        with source.indent():
            source.splice(wrapper.wrapper_call)
        namespace = {"torch": torch, "launch": operator.add}
        exec(compile(ast.parse(source.getvalue()), "<partition>", "exec"), namespace)
        x = torch.arange(8.0)
        args = ([] if kind == "no_tensor" else [x]) + ([8] if retained else [])
        expected = {
            "unused": x + 1,
            "kernel": x + 8,
            "allocation": x + 1,
            "offset": x[8:],
            "assertion": x,
            "alias": x + 8,
            "output": (x, 8),
            "no_tensor": 7,
            "augmented": x,
            "delete": x,
        }
        self.assertEqual(namespace["partition"](args), expected[kind])
        self.assertEqual(args, [])

    @parametrize(
        "name",
        [
            "cudagraph_runtime",
            "cudagraph_runtime_strict",
            "cudagraph_runtime_indirect_pointers",
        ],
    )
    def test_runtime_policy_portable_cache_key(self, name):
        key = "triton." + name
        with config.patch({key: False}):
            original = config.save_config_portable(readonly_values=True)
        with config.patch({key: True}):
            enabled = config.save_config_portable(readonly_values=True)
        if name == "cudagraph_runtime":
            self.assertIn(key, original)
            self.assertFalse(original[key])
            self.assertTrue(enabled[key])
            self.assertNotEqual(original, enabled)
        else:
            self.assertEqual(original, enabled)

    def test_symbolic_parent_policy_changes_cache_key(self):
        with config.patch({"triton.cudagraph_skip_symbolic_parents": False}):
            original = config.get_hash()
            with config.patch({"triton.cudagraph_skip_symbolic_parents": True}):
                self.assertNotEqual(config.get_hash(), original)
            self.assertEqual(config.get_hash(), original)

    def test_reset_releases_other_thread_variants(self):
        runner = _Installation(None, None, True)
        entered, release = threading.Event(), threading.Event()
        references = []
        cache_references = []
        remaining = []

        def cache_variant():
            cache = runner.local.cache
            cache_references.append(weakref.ref(cache))
            cache.variants[()] = mock.Mock()
            references.append(weakref.ref(cache.variants[()]))
            entered.set()
            release.wait(10)
            remaining.append(len(cache.variants))

        runner.local.cache.variants[()] = mock.Mock()
        references.append(weakref.ref(runner.local.cache.variants[()]))
        thread = threading.Thread(target=cache_variant)
        try:
            thread.start()
            self.assertTrue(entered.wait(10))
            self.assertEqual(len(references), 2)
            reset_cudagraph_runtime()
            self.assertEqual(runner.local.cache.variants, {})
            self.assertTrue(all(reference() is None for reference in references))
        finally:
            release.set()
            thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(remaining, [0])
        self.assertIsNone(cache_references[0]())

    @unittest.skipUnless(has_triton_package(), "Triton required")
    def test_recordings_serialize_gc_restoration(self):
        attempted, entered, release = (threading.Event() for _ in range(3))
        enabled = gc.isenabled()
        states = []

        def record():
            attempted.set()
            with _preserve_triton_modules():
                states.append(gc.isenabled())
                entered.set()
                release.wait(10)

        thread = threading.Thread(target=record)
        try:
            gc.enable()
            with mock.patch.object(gc, "get_freeze_count", return_value=1):
                with _preserve_triton_modules():
                    thread.start()
                    self.assertTrue(attempted.wait(10))
                    self.assertFalse(entered.wait(0.1))
                self.assertTrue(entered.wait(10))
                self.assertFalse(gc.isenabled())
                release.set()
                thread.join(10)
                self.assertFalse(thread.is_alive())
                self.assertEqual(states, [False])
                self.assertTrue(gc.isenabled())
        finally:
            release.set()
            if thread.ident is not None:
                thread.join(10)
            if enabled:
                gc.enable()
            else:
                gc.disable()

    @unittest.skipUnless(has_triton_package(), "Triton required")
    @parametrize("gc_enabled", [False, True])
    def test_capture_error_restores_gc(self, gc_enabled):
        enabled = gc.isenabled()
        try:
            if gc_enabled:
                gc.enable()
            else:
                gc.disable()
            with mock.patch.object(gc, "get_freeze_count", return_value=1):
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    with _preserve_triton_modules():
                        self.assertFalse(gc.isenabled())
                        raise RuntimeError("capture failed")
            self.assertEqual(gc.isenabled(), gc_enabled)
        finally:
            if enabled:
                gc.enable()
            else:
                gc.disable()

    @parametrize("offset", [0, 4, 8])
    def test_pointer_fields(self, offset):
        first = bytes(offset) + struct.pack("<Q", 0x100018) + b"abcd"
        second = bytes(offset) + struct.pack("<Q", 0x100118) + b"abcd"
        ranges = (_Range(0x100000, 512),)
        self.assertEqual(_pointer_fields(first, second, ranges), ((offset, 0, 24),))

    def test_reject_overlapping_capture_ranges(self):
        with self.assertRaisesRegex(CaptureDeclined, "overlap"):
            _RangeIndex((_Range(4096, 1024), _Range(4608, 1024)))

    def test_unowned_shift_is_not_a_pointer(self):
        self.assertEqual(
            _pointer_fields(struct.pack("<Q", 17), struct.pack("<Q", 273), ()), ()
        )

    def test_cpu_storage_pointer_is_rejected(self):
        image = struct.pack("<Q", 0x100018)
        host = _RangeIndex((_Range(0x100000, 512),))
        with self.assertRaisesRegex(CaptureDeclined, "CPU scalar storage"):
            _pointer_fields(image, image, (), host=host)

    def test_unchanged_pointer_shaped_padding(self):
        image = struct.pack("<Q", 0x100000)
        self.assertEqual(_pointer_fields(image, image, (_Range(0x100000, 512),)), ())

    def test_pointer_changes_and_library_bookkeeping(self):
        first = struct.pack("<QQ", 0x100000, 7)
        second = struct.pack("<QQ", 0x100100, 8)
        self.assertEqual(
            _pointer_fields(first, second, (_Range(0x100000, 512),)), ((0, 0, 0),)
        )

    def test_eager_allocation_and_argument_free_order(self):
        usage = MemoryUsage(
            ((0, 0, 3), (4, 4, 5)),
            (5,),
            frozenset((0,)),
            {1},
            {0: {0}, 1: {0}},
            set(),
            {0: {0}},
            {0: (0, 1)},
        )
        plan = plan_steps(usage)
        self.assertEqual(plan.outputs, (1,))
        self.assertEqual(plan.steps[0].order, (0, -3, -1, 1))
        self.assertEqual(plan.steps[0].temporaries, ((0, 0, 3),))
        self.assertEqual(plan.steps[0].freed, ((0, 1),))
        self.assertEqual(
            plan_steps(usage, argument_frees=False).steps[0].order, (0, -1, 1)
        )

    @parametrize("released", [False, True])
    def test_capture_allocation_free_order(self, released):
        ranges = (_Range(4096, 16, 0), _Range(8192, 16), _Range(12288, 16))
        events = [(4096, 16), (8192, 16), (12288, 16), (8192, 0)]
        if released:
            events.append((4096, 0))
        usage = _memory_usage(ranges, events, {2}, [torch.empty(4)], 2)
        step = plan_steps(usage).steps[0]
        self.assertEqual(step.order, (0, 1, -1, -3) if released else (0, 1, -1))
        self.assertEqual(step.freed, ((0, 4),) if released else ())

    @unittest.skipUnless(torch.backends.cuda.is_built(), "CUDA build required")
    def test_scalar_keys_preserve_float_bits(self):
        self.assertNotEqual(_key([0.0]), _key([-0.0]))
        self.assertEqual(_key([float("nan")]), _key([float("nan")]))
        self.assertNotEqual(_key([True]), _key([1]))

    @unittest.skipUnless(torch.backends.cuda.is_built(), "CUDA build required")
    def test_scalar_key_representation(self):
        nan = struct.unpack("<d", bytes.fromhex("010000000000f87f"))[0]
        other_nan = struct.unpack("<d", bytes.fromhex("020000000000f87f"))[0]
        inputs = [None, False, True, 0, 2**100, -(2**100), 0.0, -0.0, float("inf"), nan]
        expected = tuple(
            (type(x), struct.pack("<d", x) if type(x) is float else x) for x in inputs
        )
        self.assertEqual(_key(inputs), (expected, (-1,) * len(inputs), True, False))
        self.assertNotEqual(_key([nan]), _key([other_nan]))
        self.assertEqual(
            hash(_key(inputs)), hash((expected, (-1,) * len(inputs), True, False))
        )
        with torch.no_grad():
            self.assertEqual(_key(inputs)[2:], (False, False))
        with torch.inference_mode():
            self.assertEqual(_key(inputs)[2:], (False, True))

    def test_input_key_python_dispatch_is_batched(self):
        inputs = [torch.tensor(i) for i in range(256)]
        calls = []
        for args in [inputs[:1], inputs]:
            profiler = cProfile.Profile()
            key = profiler.runcall(_key, args)
            self.assertEqual(len(key[0]), len(args))
            calls.append(
                sum(
                    entry.callcount
                    for entry in profiler.getstats()
                    if not isinstance(entry.code, str)
                )
            )
        self.assertLessEqual(calls[1], calls[0] + 2)

    def test_cycle_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "cycle"):
            dependency_masks(((1,), (0,)))


@unittest.skipIf(
    not torch.cuda.is_available()
    or sys.platform != "linux"
    or torch.version.hip is not None,
    "Linux CUDA required",
)
class TestRuntimeGraph(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_graph_node_completion_dependencies(self, device):
        value = torch.arange(16, device=device, dtype=torch.float32)
        expected = (value + 1) * 2
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            output = (value + 1) * 2
        nodes = torch._C._cuda_graph_runtime_nodes(graph)
        kernels = [i for i, node in enumerate(nodes) if node["kind"] == "kernel"]
        self.assertEqual(len(kernels), 2)
        masks = dependency_masks([node["dependencies"] for node in nodes])
        first, second = kernels
        self.assertTrue(masks[first] & (1 << second) or masks[second] & (1 << first))
        graph.replay()
        self.assertEqual(output, expected)

    def test_capture_allows_background_pinned_allocations(self, device):
        requested, allocated, ready, stop = (threading.Event() for _ in range(4))
        pinned, errors = [], []

        def allocate():
            try:
                torch.cuda.set_device(device)
                pinned.append(torch.empty(1, pin_memory=True))
            except RuntimeError as error:
                errors.append(error)
            finally:
                ready.set()
            while requested.wait(30):
                requested.clear()
                if stop.is_set():
                    return
                try:
                    pinned.append(
                        torch.empty(4 * 2**20, dtype=torch.uint8, pin_memory=True)
                    )
                except RuntimeError as error:
                    errors.append(error)
                finally:
                    allocated.set()

        def fn(x):
            x.add_(1)
            return x.sin(), x[1:]

        compiled = torch.compile(
            fn, fullgraph=True, options={"triton.cudagraphs": False}
        )

        def boxed(args):
            if torch.cuda.is_current_stream_capturing():
                requested.set()
                self.assertTrue(allocated.wait(30))
                allocated.clear()
                if errors:
                    raise errors[0]
            return compiled(args.pop())

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        first = torch.randn(128, device=device)
        original = first.clone()
        self.assertEqual(runner([first]), ((original + 1).sin(), (original + 1)[1:]))
        self.assertEqual(first, original + 1)
        thread = threading.Thread(target=allocate)
        try:
            thread.start()
            self.assertTrue(ready.wait(30))
            self.assertEqual(errors, [])
            torch.cuda.synchronize(device)
            torch._C._host_emptyCache()
            before = torch.cuda.host_memory_stats()["num_host_alloc"]
            for _ in range(3):
                x = torch.randn(128, device=device)
                prior = x.clone()
                output, alias = runner([x])
                self.assertEqual(output, (prior + 1).sin())
                self.assertEqual(x, prior + 1)
                self.assertEqual(alias, x[1:])
                self.assertEqual(
                    alias.untyped_storage()._cdata, x.untyped_storage()._cdata
                )
            self.assertEqual(len(pinned), 3)
            self.assertGreaterEqual(
                torch.cuda.host_memory_stats()["num_host_alloc"] - before, 2
            )
            self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
        finally:
            stop.set()
            requested.set()
            thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_dynamo_reset_releases_graph_and_rewarms(self, device):
        calls = 0

        def boxed(args):
            nonlocal calls
            calls += 1
            return (args.pop().sin(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(3):
            value = torch.randn(32, device=device)
            self.assertEqual(runner([value]), (value.sin(),))
        self.assertEqual(calls, 3)
        reference = weakref.ref(next(iter(runner.local.cache.variants.values())))
        torch.cuda.synchronize(device)
        torch._dynamo.reset()
        self.assertIsNone(reference())
        self.assertEqual(runner.local.cache.variants, {})
        before = counters["inductor"].copy()
        value = torch.randn(32, device=device)
        self.assertEqual(runner([value]), (value.sin(),))
        self.assertEqual(calls, 4)
        self.assertEqual(
            counters["inductor"]["cudagraph_runtime_replays"],
            before["cudagraph_runtime_replays"],
        )
        self.assertEqual(
            counters["inductor"]["cudagraph_runtime_direct_calls"],
            before["cudagraph_runtime_direct_calls"] + 1,
        )
        self.assertEqual(runner([value]), (value.sin(),))
        self.assertEqual(calls, 6)
        self.assertEqual(
            counters["inductor"]["cudagraph_runtime_replays"],
            before["cudagraph_runtime_replays"] + 1,
        )

    def setUp(self):
        super().setUp()
        if torch.cuda.get_allocator_backend() != "native":
            self.skipTest("native CUDA allocator required")
        torch._dynamo.reset()
        counters.clear()
        self.tracer_modules = {
            name
            for name in sys.modules
            if name
            in (
                "torch.cuda._host_trace_tape",
                "torch.cuda._host_trace_lower_tape",
                "torch.cuda._host_trace_replay",
            )
        }

    def tearDown(self):
        try:
            loaded = {
                name
                for name in sys.modules
                if name
                in (
                    "torch.cuda._host_trace_tape",
                    "torch.cuda._host_trace_lower_tape",
                    "torch.cuda._host_trace_replay",
                )
            }
            self.assertEqual(loaded, self.tracer_modules)
        finally:
            super().tearDown()

    @parametrize(
        "dtype",
        [
            torch.bool,
            torch.uint8,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        ],
    )
    def test_batched_input_key_representation(self, device, dtype):
        base = torch.nn.Parameter(torch.empty((3, 4), device=device))
        view = base.t()
        scalar = torch.tensor(1, dtype=dtype)
        if dtype.is_complex:
            scalar = scalar.conj()
        inputs = [base, view, scalar, True, 2**100, -0.0]
        expected = tuple(
            (
                _metadata(t),
                t.untyped_storage().nbytes(),
                _scalar_bytes(t) if i == 2 else None,
            )
            for i, t in enumerate(inputs[:3])
        )
        expected += ((bool, True), (int, 2**100), (float, struct.pack("<d", -0.0)))
        key = _key(inputs)
        self.assertEqual(key, (expected, (0, 0, 2, -1, -1, -1), True, False))
        self.assertEqual(
            hash(key), hash((expected, (0, 0, 2, -1, -1, -1), True, False))
        )
        version = scalar._version
        scalar.data.fill_(0)
        self.assertEqual(scalar._version, version)
        self.assertNotEqual(key, _key(inputs))

    def test_input_key_rechecks_tensor_metadata(self, device):
        tensor = torch.empty((3, 4), device=device)
        key = _key([tensor])
        tensor.transpose_(0, 1)
        self.assertNotEqual(key, _key([tensor]))
        tensor.transpose_(0, 1)
        self.assertEqual(key, _key([tensor]))
        tensor.requires_grad_(True)
        self.assertNotEqual(key, _key([tensor]))
        first = _key([tensor, tensor])
        self.assertNotEqual(
            first, _key([tensor, tensor.detach().clone().requires_grad_(True)])
        )

    def test_input_key_rechecks_storage_and_aliases(self, device):
        tensor = torch.empty((3, 4), device=device)
        key = _key([tensor])
        version = tensor._version
        tensor.untyped_storage().resize_(128)
        self.assertEqual(tensor._version, version)
        self.assertNotEqual(key, _key([tensor]))
        alias = tensor.view_as(tensor)
        key = _key([tensor, alias])
        version = alias._version
        alias.data = alias.clone()
        self.assertEqual(alias._version, version)
        self.assertNotEqual(key, _key([tensor, alias]))

    def test_input_key_rejects_independent_overlaps_and_alignment(self, device):
        base = torch.empty(1024, device=device)
        independent = torch.from_dlpack(base)
        self.assertNotEqual(
            base.untyped_storage()._cdata, independent.untyped_storage()._cdata
        )
        with self.assertRaisesRegex(CaptureDeclined, "overlapping independent"):
            _key([base, independent])
        unaligned = torch.from_dlpack(base[1:])
        with self.assertRaisesRegex(CaptureDeclined, "not 256-byte aligned"):
            _key([unaligned])

    def test_input_key_rejects_tensor_subclasses(self, device):
        class TensorSubclass(torch.Tensor):
            pass

        tensor = torch.empty(4, device=device).as_subclass(TensorSubclass)
        with self.assertRaisesRegex(CaptureDeclined, "unsupported input type"):
            _key([tensor])

    def test_constant_opaque_input_capture_and_replay(self, device):
        from torch._library.opaque_object import (
            register_custom_class,
            unregister_custom_class,
        )

        register_custom_class(_RuntimeLayerName, typ="constant", hoist=True)
        self.addCleanup(unregister_custom_class, _RuntimeLayerName)

        @torch.library.custom_op("runtime_test::constant_opaque_input", mutates_args=())
        def opaque_op(x: torch.Tensor, name: _RuntimeLayerName) -> torch.Tensor:
            return x * 2 if name.value == "double" else x.square()

        @opaque_op.register_fake
        def _(x, name):
            return torch.empty_like(x)

        def fn(x, label):
            return opaque_op(x, _RuntimeLayerName(label))

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        retained = []
        graphs_before = counters["stats"]["unique_graphs"]
        for step, value in enumerate(["double", "square"] * 4):
            x = torch.randn(128, device=device)
            expected = x * 2 if value == "double" else x.square()
            before = counters["inductor"].copy()
            actual = compiled(x, value)
            self.assertEqual(actual, expected)
            if step >= 2:
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    before["cudagraph_runtime_replays"],
                )
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_direct_calls"],
                    before["cudagraph_runtime_direct_calls"],
                )
            if step >= 4:
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_captures"],
                    before["cudagraph_runtime_captures"],
                )
            retained.append((actual, expected))
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        self.assertEqual(counters["stats"]["unique_graphs"] - graphs_before, 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    @parametrize("subclass,requires_grad", [(True, False), (True, True), (False, True)])
    def test_parameter_subclass_capture_and_replay(
        self, device, subclass, requires_grad
    ):
        class ScaleParameter(torch.nn.Parameter):
            pass

        parameter = ScaleParameter if subclass else torch.nn.Parameter

        def fn(x, scale):
            return (x * scale).sin()

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        retained = []
        for step in range(6):
            x = torch.randn(128, device=device)
            scale = parameter(
                torch.randn(128, device=device), requires_grad=requires_grad
            )
            key = _key([scale, scale])
            plain = torch.nn.Parameter(
                scale.detach().clone(), requires_grad=requires_grad
            )
            self.assertEqual(key, _key([plain, plain]))
            self.assertNotEqual(key, _key([scale, plain]))
            expected = fn(x, plain)
            before = counters["inductor"].copy()
            actual = compiled(x, scale)
            self.assertEqual(actual, expected)
            if step:
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    before["cudagraph_runtime_replays"],
                )
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_direct_calls"],
                    before["cudagraph_runtime_direct_calls"],
                )
            if step > 1:
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_captures"],
                    before["cudagraph_runtime_captures"],
                )
            if requires_grad:
                before = counters["inductor"].copy()
                actual.sum().backward()
                expected.sum().backward()
                self.assertEqual(scale.grad, plain.grad)
                # Direct and captured forwards can save different requires_grad flags.
                if step > 1:
                    self.assertGreater(
                        counters["inductor"]["cudagraph_runtime_replays"],
                        before["cudagraph_runtime_replays"],
                    )
                    self.assertEqual(
                        counters["inductor"]["cudagraph_runtime_direct_calls"],
                        before["cudagraph_runtime_direct_calls"],
                    )
                if step > 2:
                    self.assertEqual(
                        counters["inductor"]["cudagraph_runtime_captures"],
                        before["cudagraph_runtime_captures"],
                    )
            retained.append((actual, expected))
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        self.assertGreaterEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    def test_input_key_does_not_retain_storage(self, device):
        gc.collect()
        allocated = torch.cuda.memory_allocated(device)
        tensor = torch.empty(4096, device=device)
        reference = weakref.ref(tensor)
        key = _key([tensor])
        del tensor
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(torch.cuda.memory_allocated(device), allocated)
        self.assertEqual(len(key[0]), 1)

    @parametrize("size", [1024, 4096])
    def test_compile_addresses_and_retained_outputs(self, device, size):
        def fn(x, y):
            return (x.sin() + y).cos()

        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            retained = []
            for _ in range(4):
                x = torch.randn(size, device=device)
                y = torch.randn_like(x)
                expected = fn(x, y)
                actual = compiled(x, y)
                self.assertEqual(actual, expected)
                retained.append((actual, expected.clone()))
            for actual, expected in retained:
                self.assertEqual(actual, expected)
        self.assertGreaterEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    @parametrize("alias_input", [False, True])
    def test_compiled_registered_pytree_outputs(self, device, alias_input):
        from torch.utils import _pytree

        @dataclasses.dataclass
        class Result:
            loc: torch.Tensor
            scale: torch.Tensor
            view: torch.Tensor

        _pytree.register_dataclass(Result)
        self.addCleanup(_pytree._deregister_pytree_node, Result)

        def fn(value):
            loc = value.sin()
            scale = (value.square() + 1).sqrt()
            return Result(loc, scale, value[1:] if alias_input else loc[1:])

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        inputs, retained = [], []
        for step in range(6):
            value = torch.randn(4096, device=device)
            reference_input = value.clone()
            expected = fn(reference_input)
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(value)
            self.assertIsInstance(actual, Result)
            self.assertEqual(value, reference_input)
            self.assertEqual(_pytree.tree_leaves(actual), _pytree.tree_leaves(expected))
            owner = value if alias_input else actual.loc
            self.assertEqual(
                actual.view.untyped_storage().data_ptr(),
                owner.untyped_storage().data_ptr(),
            )
            self.assertEqual(actual.view.storage_offset(), owner.storage_offset() + 1)
            inputs.append(value)
            retained.append((actual, expected))
            if step >= 2:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                key = "cudagraph_runtime_replays"
                self.assertGreater(counters["inductor"][key], before[key])
        self.assertEqual(len({value.data_ptr() for value in inputs}), len(inputs))
        for actual, expected in retained:
            self.assertEqual(_pytree.tree_leaves(actual), _pytree.tree_leaves(expected))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, "FP8 support required")
    def test_fp8_scaled_mm_with_amax_history(self, device):
        def fn(value, weight, weight_scale, history):
            maximum = value.abs().amax()
            scale = (maximum / 448).clamp_min(1e-12)
            quantized = (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            result = torch._scaled_mm(
                quantized,
                weight,
                scale.reshape(1),
                weight_scale,
                out_dtype=torch.bfloat16,
            )
            history.copy_(torch.cat((maximum.reshape(1), history[:-1])))
            return result, history[1:3]

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        history = torch.zeros(8, device=device)
        reference_history = history.clone()
        inputs, retained = [], []
        for step in range(6):
            value = torch.randn(128, 128, device=device) * (step + 1)
            weight = torch.randn_like(value).to(torch.float8_e4m3fn).t()
            weight_scale = torch.full((1,), 1 / (step + 1), device=device)
            expected = fn(value, weight, weight_scale, reference_history)
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(value, weight, weight_scale, history)
            self.assertEqual(actual, expected)
            self.assertEqual(history, reference_history)
            self.assertEqual(
                actual[1].untyped_storage().data_ptr(),
                history.untyped_storage().data_ptr(),
            )
            self.assertEqual(actual[1].storage_offset(), 1)
            inputs.append((value, weight, weight_scale))
            retained.append((actual[0], expected[0]))
            if step >= 2:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                key = "cudagraph_runtime_replays"
                self.assertGreater(counters["inductor"][key], before[key])
        for index in range(3):
            self.assertEqual(
                len({values[index].data_ptr() for values in inputs}), len(inputs)
            )
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    def test_compiled_integer_generation_outputs(self, device):
        def fn(logits, tokens):
            next_token = logits.argmax(-1, keepdim=True)
            return torch.cat((tokens, next_token), dim=-1), next_token.squeeze(-1)

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        inputs, retained = [], []
        for step in range(6):
            logits = torch.arange(64, device=device, dtype=torch.float32)
            logits = logits.expand(16, -1).roll(step, dims=-1)
            tokens = torch.full((16, 7), step, device=device, dtype=torch.int64)
            expected = fn(logits, tokens)
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(logits, tokens)
            self.assertEqual(actual, expected)
            for output in actual:
                self.assertEqual(output.dtype, torch.int64)
            inputs.append((logits, tokens))
            retained.append((actual, expected))
            if step >= 2:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                key = "cudagraph_runtime_replays"
                self.assertGreater(counters["inductor"][key], before[key])
        for index in range(2):
            self.assertEqual(
                len({pair[index].data_ptr() for pair in inputs}), len(inputs)
            )
        for actual, expected in retained:
            self.assertEqual(actual, expected)

    @parametrize("dtype", [torch.float32, torch.float64])
    def test_unregistered_static_cache_mutation(self, device, dtype):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cache = torch.zeros(4, 8, device=device, dtype=dtype)
                torch._dynamo.mark_static_address(self.cache)

            def forward(self, value, positions):
                self.cache.index_add_(0, positions, value)
                return self.cache.clone(), self.cache[:, 1:]

        model, reference = Model(), Model()
        self.assertEqual(model.state_dict(), {})
        compiled = torch.compile(
            model,
            fullgraph=True,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        inputs, snapshots, views = [], [], []
        for step in range(6):
            value = torch.full((1, 8), step + 1, device=device, dtype=dtype)
            positions = torch.tensor([step % 4], device=device)
            expected, _ = reference(value, positions)
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual, view = compiled(value, positions)
            self.assertEqual(actual, expected)
            self.assertEqual(model.cache, reference.cache)
            self.assertEqual(view, reference.cache[:, 1:])
            self.assertEqual(view.untyped_storage().data_ptr(), model.cache.data_ptr())
            self.assertEqual(view.storage_offset(), 1)
            inputs.append((value, positions))
            snapshots.append((actual, expected))
            views.append(view)
            if step >= 2:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                key = "cudagraph_runtime_replays"
                self.assertGreater(counters["inductor"][key], before[key])
        for index in range(2):
            self.assertEqual(
                len({pair[index].data_ptr() for pair in inputs}), len(inputs)
            )
        for actual, expected in snapshots:
            self.assertEqual(actual, expected)
        for view in views:
            self.assertEqual(view, reference.cache[:, 1:])

    def test_copied_module_autograd_grad_replay(self, device):
        class Learner(torch.nn.Linear):
            def forward(self, value, weights):
                return torch.nn.functional.linear(value, *weights)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = Learner(8, 4, device=device)

            def forward(self, value, target):
                layer = deepcopy(self.layer)
                weights = list(layer.parameters())
                for _ in range(3):
                    prediction = layer(value, weights)
                    loss = torch.nn.functional.mse_loss(prediction, target)
                    gradients = torch.autograd.grad(loss, weights)
                    weights = [p - 0.1 * g for p, g in zip(weights, gradients)]
                return layer(value, weights).detach()

        model = Model().eval()
        reference = deepcopy(model)
        original = {name: value.clone() for name, value in model.state_dict().items()}
        compiled = torch.compile(
            model,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        inputs, retained = [], []
        for step in range(8):
            value = torch.randn(32, 8, device=device)
            target = torch.randn(32, 4, device=device)
            saved = value.clone(), target.clone()
            expected = reference(value, target)
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            rng = torch.cuda.get_rng_state(device)
            actual = compiled(value, target)
            self.assertEqual(actual, expected)
            self.assertFalse(actual.requires_grad)
            self.assertEqual((value, target), saved)
            self.assertEqual(model.state_dict(), original, atol=0, rtol=0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            inputs.append((value, target))
            retained.append((actual, expected))
            if step >= 5:
                self.assertEqual(torch.cuda.get_rng_state(device), rng)
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                key = "cudagraph_runtime_replays"
                self.assertGreater(counters["inductor"][key], before[key])
        for index in range(2):
            self.assertEqual(
                len({pair[index].data_ptr() for pair in inputs}), len(inputs)
            )
        for actual, expected in retained:
            self.assertEqual(actual, expected)

    @parametrize("backward", [False, True])
    def test_replay_around_eager_lstm(self, device, backward):
        def before_rnn(value):
            return value.sin() + value * 0.25

        def after_rnn(value):
            return value.cos() + value * 0.5

        model = torch.nn.LSTM(
            16, 8, num_layers=2, bidirectional=True, batch_first=True, device=device
        ).train(backward)
        model.requires_grad_(backward)
        reference = deepcopy(model)
        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
        }
        before = torch.compile(before_rnn, fullgraph=True, options=options)
        after = torch.compile(after_rnn, fullgraph=True, options=options)
        inputs, retained = [], []
        for step in range(8):
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            value = torch.randn(4, 12, 16, device=device, requires_grad=backward)
            expected_input = value.detach().clone().requires_grad_(backward)
            counts = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            intermediate, hidden = model(before(value))
            actual = after(intermediate)
            expected_intermediate, expected_hidden = reference(
                before_rnn(expected_input)
            )
            expected = after_rnn(expected_intermediate)
            self.assertEqual(actual, expected)
            self.assertEqual(hidden, expected_hidden)
            if backward:
                actual.sum().backward()
                expected.sum().backward()
                self.assertEqual(value.grad, expected_input.grad)
                self.assertEqual(
                    [parameter.grad for parameter in model.parameters()],
                    [parameter.grad for parameter in reference.parameters()],
                )
            inputs.append(value)
            actual_state = (
                actual.detach(),
                intermediate.detach(),
                tuple(value.detach() for value in hidden),
            )
            expected_state = (
                expected.detach().clone(),
                expected_intermediate.detach().clone(),
                tuple(value.detach().clone() for value in expected_hidden),
            )
            retained.append((actual_state, expected_state))
            if step >= 5:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], counts[key])
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    counts["cudagraph_runtime_replays"],
                )
        self.assertEqual(len({value.data_ptr() for value in inputs}), len(inputs))
        for actual, expected in retained:
            self.assertEqual(actual, expected)

    def test_aliases_and_input_view(self, device):
        def fn(x):
            y = x.sin()
            return y, y.view(-1), x[1:]

        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(3):
                x = torch.randn(16, 16, device=device)
                a, b, c = compiled(x)
                self.assertEqual(a, x.sin())
                self.assertEqual(b, a.view(-1))
                self.assertEqual(
                    a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()
                )
                self.assertEqual(
                    c.untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
                )

    def test_convolution_library_parameters(self, device):
        def fn(x, weight, bias):
            return torch.nn.functional.conv2d(x, weight, bias)

        with (
            config.patch(
                {
                    "triton.cudagraphs": True,
                    "triton.cudagraph_runtime": True,
                    "triton.cudagraph_runtime_strict": True,
                }
            ),
            torch.backends.cudnn.flags(enabled=False),
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(3):
                x = torch.randn(2, 3, 19, 19, device=device)
                weight = torch.randn(8, 3, 3, 3, device=device)
                bias = torch.randn(8, device=device)
                self.assertEqual(compiled(x, weight, bias), fn(x, weight, bias))
        self.assertGreaterEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    @parametrize("groups", [1, 4])
    def test_cudnn_convolution_training_buffers(self, device, groups):
        if not torch.backends.cudnn.is_available():
            self.skipTest("cuDNN is required")
        model = torch.nn.Sequential(
            torch.nn.Conv2d(8, 12, 3, padding=1, groups=groups),
            torch.nn.BatchNorm2d(12),
            torch.nn.SiLU(),
        ).to(device)
        reference = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=True)
        reference_optimizer = torch.optim.SGD(
            reference.parameters(), lr=0.01, foreach=True
        )
        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_runtime_indirect_pointers": False,
        }
        retained = []
        with torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=True, allow_tf32=False
        ):
            compiled = torch.compile(model, fullgraph=True, options=options)
            for step in range(6):
                optimizer.zero_grad(set_to_none=True)
                reference_optimizer.zero_grad(set_to_none=True)
                x = torch.randn(2, 8, 17, 19, device=device, requires_grad=True)
                expected_x = x.detach().clone().requires_grad_()
                before = counters["inductor"].copy()
                graphs = counters["stats"]["unique_graphs"]
                actual = compiled(x)
                expected = reference(expected_x)
                self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
                replays = counters["inductor"]["cudagraph_runtime_replays"]
                if step >= 3:
                    self.assertGreater(replays, before["cudagraph_runtime_replays"])
                actual.square().mean().backward()
                expected.square().mean().backward()
                self.assertEqual(x.grad, expected_x.grad, atol=1e-4, rtol=1e-4)
                self.assertEqual(
                    [parameter.grad for parameter in model.parameters()],
                    [parameter.grad for parameter in reference.parameters()],
                    atol=1e-4,
                    rtol=1e-4,
                )
                optimizer.step()
                reference_optimizer.step()
                self.assertEqual(
                    model.state_dict(), reference.state_dict(), atol=1e-4, rtol=1e-4
                )
                self.assertEqual(model[1].num_batches_tracked.item(), step + 1)
                retained.append((actual.detach(), expected.detach().clone()))
                if step >= 3:
                    self.assertGreater(
                        counters["inductor"]["cudagraph_runtime_replays"], replays
                    )
                    self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                    for name in ["direct_calls", "captures", "declines"]:
                        key = "cudagraph_runtime_" + name
                        self.assertEqual(counters["inductor"][key], before[key])
            for actual, expected in retained:
                self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)

    def test_empty_outputs_and_storage_aliases(self, device):
        def boxed(args):
            x, empty = args
            args.clear()
            output = torch.empty_strided((1, 0), (7, 3), device=device)
            view = output.as_strided((0, 1), (5, 1), 2)
            return (
                output,
                output,
                view,
                empty,
                empty.as_strided((0,), (2,), 3),
                x[3:3],
                x.sin(),
            )

        runner = _Installation(boxed, torch.device(device).index, True)
        retained = []
        for _ in range(3):
            x = torch.randn(16, device=device)
            empty = torch.empty_strided((2, 0), (9, 2), device=device)
            outputs = runner([x, empty])
            self.assertIs(outputs[0], outputs[1])
            self.assertEqual(
                outputs[0].untyped_storage()._cdata, outputs[2].untyped_storage()._cdata
            )
            self.assertEqual(
                outputs[3].untyped_storage()._cdata, empty.untyped_storage()._cdata
            )
            self.assertEqual(
                outputs[4].untyped_storage()._cdata, empty.untyped_storage()._cdata
            )
            self.assertEqual(
                outputs[5].untyped_storage()._cdata, x.untyped_storage()._cdata
            )
            expected = boxed([x, empty])
            for actual, reference in zip(outputs, expected):
                self.assertEqual(actual, reference)
                self.assertEqual(actual.stride(), reference.stride())
                self.assertEqual(actual.storage_offset(), reference.storage_offset())
            retained.append(outputs)
        self.assertNotEqual(
            retained[0][0].untyped_storage()._cdata,
            retained[1][0].untyped_storage()._cdata,
        )
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    def test_discarded_empty_input_is_not_output_alias(self, device):
        def boxed(args):
            x = args[0]
            args.clear()
            return torch.empty(0, device=device), x.sin()

        runner = _Installation(boxed, torch.device(device).index, True)
        for _ in range(3):
            x = torch.randn(16, device=device)
            empty = torch.empty(0, device=device)
            output, actual = runner([x, empty])
            self.assertNotEqual(
                output.untyped_storage()._cdata, empty.untyped_storage()._cdata
            )
            self.assertEqual(actual, x.sin())
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    def test_device_copy_relocation(self, device):
        def boxed(args):
            x = args[0]
            args.clear()
            temporary = torch.empty_like(x)
            temporary.copy_(x)
            return (temporary.cos(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        with mock.patch(
            "torch._inductor.cudagraph_runtime._build_variant", wraps=_build_variant
        ) as build:
            for _ in range(3):
                x = torch.randn(32768, device=device)
                self.assertEqual(runner([x]), (x.cos(),))
        self.assertEqual(build.call_count, 1)
        for capture in build.call_args.args[:2]:
            copies = [node for node in capture.nodes if node["kind"] == "memcpy"]
            self.assertEqual(len(copies), 1)
            self.assertEqual(copies[0]["height"], 1)
            self.assertEqual((copies[0]["src_pitch"], copies[0]["dst_pitch"]), (0, 0))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    @parametrize("height", [1, 7, 73])
    @parametrize("infer_kind", [False, True])
    def test_pitched_device_copy_relocation(self, device, height, infer_kind):
        from cuda.bindings import runtime

        from torch.cuda._utils import _check_cuda_bindings

        def boxed(args):
            x = args[0]
            args.clear()
            y = torch.empty((height, 37), device=device, dtype=torch.uint8)
            _check_cuda_bindings(
                runtime.cudaMemcpy2DAsync(
                    y.data_ptr() + 5,
                    37,
                    x.data_ptr() + 3,
                    31,
                    17,
                    height,
                    runtime.cudaMemcpyKind.cudaMemcpyDefault
                    if infer_kind
                    else runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                    torch.cuda.current_stream(device).cuda_stream,
                )
            )
            return (y[:, 5:22],)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(3):
            x = torch.randint(0, 256, (height, 31), device=device, dtype=torch.uint8)
            self.assertEqual(runner([x]), (x[:, 3:20],))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_inferred_host_copy_is_rejected(self, device):
        from cuda.bindings import runtime

        from torch.cuda._utils import _check_cuda_bindings

        host = torch.arange(64, dtype=torch.uint8, pin_memory=True)

        def boxed(args):
            x = args[0]
            args.clear()
            y = torch.empty_like(x)
            _check_cuda_bindings(
                runtime.cudaMemcpyAsync(
                    y.data_ptr(),
                    host.data_ptr(),
                    64,
                    runtime.cudaMemcpyKind.cudaMemcpyDefault,
                    torch.cuda.current_stream(device).cuda_stream,
                )
            )
            return (y,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        self.assertEqual(
            runner([torch.empty(64, device=device, dtype=torch.uint8)]),
            (host.to(device),),
        )
        with self.assertRaisesRegex(RuntimeError, "linear and pitched device copies"):
            runner([torch.empty(64, device=device, dtype=torch.uint8)])

    @parametrize("dtype", [torch.float32, torch.complex64])
    def test_cpu_outputs_and_host_transfers(self, device, dtype):
        def fn(x, cpu):
            host = cpu.sin()
            return (x + host.to(x.device)).cos(), host

        with config.patch(
            {
                "graph_partition": True,
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(3):
                x = torch.randn(64, device=device, dtype=dtype)
                cpu = torch.randn(64, dtype=dtype)
                self.assertEqual(compiled(x, cpu), fn(x, cpu))
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    def test_compiled_cpu_scalar_outputs_and_backward(self, device):
        def fn(value):
            scalar = torch.scalar_tensor(value.numel(), dtype=torch.int64, device="cpu")
            return value.sin(), scalar

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "graph_partition": True,
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        retained = []
        for step in range(7):
            value = torch.randn(4096, device=device, requires_grad=True)
            reference = value.detach().clone().requires_grad_()
            before = counters["inductor"].copy()
            actual, scalar = compiled(value)
            expected, expected_scalar = fn(reference)
            self.assertEqual(actual, expected)
            self.assertEqual(scalar, expected_scalar)
            self.assertEqual(scalar.device.type, "cpu")
            self.assertNotIn(
                scalar.untyped_storage()._cdata,
                [item[2].untyped_storage()._cdata for item in retained],
            )
            forward_replays = counters["inductor"]["cudagraph_runtime_replays"]
            actual.sum().backward()
            expected.sum().backward()
            self.assertEqual(value.grad, reference.grad)
            if step >= 4:
                self.assertGreater(forward_replays, before["cudagraph_runtime_replays"])
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"], forward_replays
                )
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
            scalar.fill_(-step - 1)
            retained.append(
                (actual.detach(), expected.detach().clone(), scalar, -step - 1)
            )
        for actual, expected, scalar, expected_scalar in retained:
            self.assertEqual(actual, expected)
            self.assertEqual(scalar, torch.tensor(expected_scalar, dtype=torch.int64))

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_symbolic_parent_exclusion_keeps_static_replay(self, device):
        def changing(x, start):
            indices = torch.nonzero(x).flatten()
            x.add_(1)
            return indices, x.sin(), x[start:]

        options = {
            "graph_partition": True,
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_skip_dynamic_graphs": True,
            "triton.cudagraph_skip_symbolic_parents": True,
        }
        dynamic = torch.compile(changing, fullgraph=True, options=options)
        stable = torch.compile(lambda x: x.cos(), fullgraph=True, options=options)
        for count in [3, 7, 1, 0, 17, 31]:
            x = torch.zeros(32, device=device)
            x[:count] = 1
            reference = x.clone()
            start = count % 8
            before = counters["inductor"].copy()
            actual = dynamic(x, start)
            self.assertEqual(actual, changing(reference, start))
            self.assertEqual(x, reference)
            self.assertEqual(actual[2].data_ptr(), x[start:].data_ptr())
            for name in ["direct_calls", "captures", "replays", "declines"]:
                key = "cudagraph_runtime_" + name
                self.assertEqual(counters["inductor"][key], before[key])
            self.assertEqual(stable(x), x.cos())
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 5)

    @parametrize("backward", [False, True])
    def test_partition_drops_unused_routing_scalars(self, device, backward):
        def routed(x, weights, counts, indices):
            first, second = torch.split(x, counts)
            outputs = torch.cat((first @ weights[0], second @ weights[1]))
            return torch.zeros_like(x).index_add(0, indices, outputs)

        options = {
            "graph_partition": True,
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_skip_dynamic_graphs": True,
            "triton.cudagraph_skip_symbolic_parents": False,
        }
        compiled = torch.compile(routed, fullgraph=True, dynamic=True, options=options)
        for step, count in enumerate([3, 3, 3, 4, 7, 12, 5, 18]):
            x = torch.randn(32, 16, device=device, requires_grad=backward)
            weights = torch.randn(2, 16, 16, device=device, requires_grad=backward)
            indices = torch.randperm(32, device=device)
            for value in (x, weights, indices):
                torch._dynamo.mark_static(value)
            reference = [
                value.detach().clone().requires_grad_(backward)
                for value in (x, weights)
            ]
            counts = [count, 32 - count]
            before = counters["inductor"].copy()
            actual = compiled(x, weights, counts, indices)
            expected = routed(*reference, counts, indices)
            self.assertEqual(actual, expected)
            if backward:
                replays = counters["inductor"]["cudagraph_runtime_replays"]
                actual.sum().backward()
                expected.sum().backward()
                self.assertEqual(
                    [x.grad, weights.grad], [value.grad for value in reference]
                )
                if step >= 3:
                    self.assertGreater(
                        counters["inductor"]["cudagraph_runtime_replays"], replays
                    )
            if step >= 3:
                for name in ["direct_calls", "captures", "declines"]:
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], before[key])
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    before["cudagraph_runtime_replays"],
                )

    @parametrize("backward", [False, True])
    def test_grouped_mm_changing_device_offsets(self, device, backward):
        if torch.cuda.get_device_capability(device)[0] not in (9, 10):
            self.skipTest("capture-safe BF16 grouped GEMM requires SM90 or SM100")

        def fn(x, weights, offsets):
            return torch._grouped_mm(x, weights, offs=offsets).sin()

        options = {
            "graph_partition": True,
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_runtime_indirect_pointers": False,
            "triton.cudagraph_skip_dynamic_graphs": True,
        }
        # Forward replay detaches a saved tensor, warming a second backward key.
        boundaries = [
            [16, 32, 48, 64],
            [16, 32, 48, 64],
            [16, 32, 48, 64],
            [8, 24, 40, 64],
            [0, 8, 32, 64],
            [24, 24, 56, 64],
        ]
        retained = []
        backend = torch.backends.cuda.matmul
        previous = backend.prefer_cublaslt_grouped_gemm
        backend.prefer_cublaslt_grouped_gemm = False
        self.addCleanup(setattr, backend, "prefer_cublaslt_grouped_gemm", previous)
        compiled = torch.compile(fn, fullgraph=True, options=options)
        for step, values in enumerate(boundaries):
            x = torch.randn(
                64, 32, device=device, dtype=torch.bfloat16, requires_grad=backward
            )
            weights = torch.randn(
                4, 32, 32, device=device, dtype=torch.bfloat16
            ).transpose(-2, -1)
            weights.requires_grad_(backward)
            offsets = torch.tensor(values, device=device, dtype=torch.int32)
            reference = [
                value.detach().clone().requires_grad_(backward)
                for value in (x, weights)
            ]
            before = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(x, weights, offsets)
            expected = fn(*reference, offsets.clone())
            self.assertEqual(actual, expected)
            if backward:
                actual.sum().backward()
                expected.sum().backward()
                self.assertEqual(
                    [x.grad, weights.grad], [value.grad for value in reference]
                )
            retained.append((actual.detach(), expected.detach().clone()))
            if step >= 3:
                for name in ["direct_calls", "captures", "declines"]:
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(
                        counters["inductor"][key], before[key], msg=f"{step=}, {key=}"
                    )
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_replays"]
                    - before["cudagraph_runtime_replays"],
                    1 + backward,
                )
        self.assertEqual(
            counters["inductor"]["cudagraph_runtime_captures"], 2 * (1 + backward)
        )
        for actual, expected in retained:
            self.assertEqual(actual, expected)

    def test_partition_template_input_layout_symbols(self, device):
        from torch._inductor.utils import run_and_get_code

        @torch.library.custom_op(
            "runtime_test::partition_template_clone",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def unsafe_clone(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @unsafe_clone.register_fake
        def _(x):
            return torch.empty_like(x)

        def fn(x, weight):
            return (unsafe_clone(x) @ unsafe_clone(weight)).sin()

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={
                "graph_partition": True,
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
                "max_autotune_gemm": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "epilogue_fusion": False,
            },
        )
        for step, reduction in enumerate([32, 32, 32, 48, 48, 48, 32, 48]):
            x = torch.randint(-2, 3, (64, reduction), device=device).float()
            weight = torch.randint(-2, 3, (reduction, 64), device=device).float()
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(weight, 0)
            if step == 0:
                actual, code = run_and_get_code(compiled, x, weight)
                self.assertNotIn("extern_kernels.mm", "\n".join(code))
            else:
                actual = compiled(x, weight)
            self.assertEqual(actual, fn(x, weight))
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_symbolic_expert_offsets_backward(self, device):
        def routed(x, weights, mask):
            count = torch.nonzero(mask).shape[0]
            first = x[:count] @ weights[0]
            second = x[count:] @ weights[1]
            return first.sin().sum() + second.cos().sum()

        def stable(x, weight):
            return (x @ weight).sin().square().sum()

        options = {
            "graph_partition": True,
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_skip_dynamic_graphs": True,
            "triton.cudagraph_skip_symbolic_parents": True,
        }
        dynamic = torch.compile(routed, fullgraph=True, options=options)
        static = torch.compile(stable, fullgraph=True, options=options)
        for step, count in enumerate([3, 7, 1, 17, 31, 5]):
            x = torch.randn(32, 16, device=device, requires_grad=True)
            weights = torch.randn(2, 16, 16, device=device, requires_grad=True)
            reference = [
                value.detach().clone().requires_grad_() for value in (x, weights)
            ]
            mask = torch.arange(32, device=device) < count
            before = counters["inductor"].copy()
            actual = dynamic(x, weights, mask)
            expected = routed(*reference, mask)
            self.assertEqual(actual, expected)
            actual.backward()
            expected.backward()
            self.assertEqual(
                [x.grad, weights.grad], [value.grad for value in reference]
            )
            for name in ["direct_calls", "captures", "replays", "declines"]:
                key = "cudagraph_runtime_" + name
                self.assertEqual(counters["inductor"][key], before[key])

            x.grad = weights.grad = None
            weight = weights[0].detach().clone().requires_grad_()
            reference = [
                value.detach().clone().requires_grad_() for value in (x, weight)
            ]
            actual = static(x, weight)
            expected = stable(*reference)
            self.assertEqual(actual, expected)
            actual.backward()
            expected.backward()
            self.assertEqual([x.grad, weight.grad], [value.grad for value in reference])
            if step >= 2:
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_captures"],
                    before["cudagraph_runtime_captures"],
                )
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    before["cudagraph_runtime_replays"],
                )
        self.assertGreater(counters["inductor"]["cudagraph_runtime_captures"], 0)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    @parametrize("conj", [False, True])
    @parametrize("neg", [False, True])
    def test_conjugate_and_negative_views(self, device, conj, neg):
        def boxed(args):
            x = args[0]
            args.clear()
            y = x.clone()
            view = y.conj()
            return y, view, view, torch._neg_view(y), x.conj()

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(3):
            x = torch.randn(32, device=device, dtype=torch.complex64)
            if conj:
                x = x.conj()
            if neg:
                x = torch._neg_view(x)
            actual = runner([x])
            expected = boxed([x])
            self.assertEqual(actual, expected)
            self.assertEqual(
                [(t.is_conj(), t.is_neg()) for t in actual],
                [(t.is_conj(), t.is_neg()) for t in expected],
            )
            self.assertIs(actual[1], actual[2])
            self.assertEqual(
                actual[0].untyped_storage().data_ptr(),
                actual[1].untyped_storage().data_ptr(),
            )
            self.assertEqual(
                actual[-1].untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
            )
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_capture_allocator_preserves_distinct_ranges(self, device):
        def boxed(args):
            x = args[0]
            args.clear()
            a = torch.empty_like(x)
            a.copy_(x)
            del a
            return (x + 1,)

        with torch.cuda.device(device):
            graphs = [torch.cuda.CUDAGraph(keep_graph=True) for _ in range(2)]
            allocators = torch._C._cuda_graph_capture_allocators(
                graphs[0].get_mem_allocator()
            )
            stream = torch.cuda.Stream(device=device)
            x = torch.randn(1024, device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first = _capture(boxed, [x], graphs[0], allocators[0], stream)
                second = _capture(boxed, [x], graphs[1], allocators[1], stream)
                self.assertGreaterEqual(len(first.ranges), 3)
                self.assertEqual(len(first.ranges), len(second.ranges))
                for a, b in zip(first.ranges, second.ranges):
                    self.assertEqual(b.address - a.address, 256)
                    self.assertEqual(a.size, b.size)
                ranges = sorted(first.ranges, key=lambda r: r.address)
                for a, b in pairwise(ranges):
                    self.assertLessEqual(a.address + a.size, b.address)
                first.outputs = second.outputs = ()
                first.inputs.clear()
                second.inputs.clear()
                for graph in graphs:
                    graph.reset()
                first.pool = second.pool = None

    def test_rng_replay_advances_and_reseeds(self, device):
        def fn(x):
            return x + torch.rand_like(x)

        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            x = torch.zeros(1024, device=device)
            torch.manual_seed(123)
            first = compiled(x)
            second = compiled(x)
            self.assertNotEqual(first, second)
            torch.manual_seed(123)
            self.assertEqual(compiled(x), first)
        self.assertGreaterEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    @parametrize("dropout", [False, True])
    @config.patch({"fallback_random": False, "align_random_eager": False})
    def test_compiled_rng_sequence_matches_no_graphs(self, device, dropout):
        def fn(x):
            if dropout:
                return torch.nn.functional.dropout(x, p=0.2, training=True)
            return x + torch.rand_like(x)

        value = torch.ones((32, 1280), device=device)
        expected, states = [], []
        # Inductor's RNG implementation can differ from eager's.
        with config.patch(
            {"triton.cudagraphs": False, "triton.cudagraph_runtime": False}
        ):
            baseline = torch.compile(fn, fullgraph=True)
            torch.manual_seed(123)
            for _ in range(6):
                expected.append(baseline(value))
                states.append(torch.cuda.get_rng_state(device))

        torch._dynamo.reset()
        counters.clear()
        outputs = []
        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            torch.manual_seed(123)
            for step in range(6):
                actual = compiled(value)
                self.assertEqual(actual, expected[step], atol=0, rtol=0)
                self.assertEqual(torch.cuda.get_rng_state(device), states[step])
                outputs.append(actual)
            for actual, reference in zip(outputs, expected):
                self.assertEqual(actual, reference, atol=0, rtol=0)

        for name, count in [
            ("direct_calls", 1),
            ("captures", 2),
            ("replays", 5),
            ("declines", 0),
        ]:
            self.assertEqual(counters["inductor"]["cudagraph_runtime_" + name], count)

    @parametrize("keep", ["none", "tensor", "view", "storage"])
    @parametrize("deterministic", [False, True])
    def test_eager_planner_reuses_only_dead_input_storage(
        self, device, keep, deterministic
    ):
        def boxed(args):
            x = args.pop()
            scalar = x.sum()
            del x
            return (scalar.expand(786_000).clone(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(4):
            args = [torch.ones(786_000, device=device)]
            ptr = args[0].data_ptr()
            retained = {
                "none": lambda: None,
                "tensor": lambda: args[0],
                "view": lambda: args[0].view(-1),
                "storage": lambda: args[0].untyped_storage(),
            }[keep]()
            replay = counters["inductor"]["cudagraph_runtime_replays"] > 0
            with DeterministicGuard(deterministic):
                (out,) = runner(args)
            self.assertEqual(args, [])
            self.assertEqual(out, torch.full_like(out, 786_000))
            if replay:
                self.assertEqual(out.data_ptr() == ptr, keep == "none")
            if isinstance(retained, torch.Tensor):
                self.assertEqual(retained, torch.ones_like(retained))
            del out, retained
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)

    def test_captured_deterministic_fill_after_input_read(self, device):
        def boxed(args):
            x = args.pop()
            scalar = x.sum()
            del x
            return scalar, torch.empty(786_000, device=device)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        with DeterministicGuard(True):
            for _ in range(3):
                inputs = [torch.ones(786_000, device=device)]
                pointer = inputs[0].data_ptr()
                replay = counters["inductor"]["cudagraph_runtime_replays"] > 0
                scalar, output = runner(inputs)
                self.assertEqual(scalar, 786_000)
                self.assertEqual(
                    torch.isnan(output), torch.ones_like(output, dtype=torch.bool)
                )
                if replay:
                    self.assertEqual(output.data_ptr(), pointer)
                del scalar, output
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_boxed_miss_preserves_inputs(self, device):
        def boxed(args):
            return (args.pop().sin(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        x = torch.randn(1024, device=device)
        runner([x])
        runner([x])
        variant = runner.local.cache.variants[_key([x])]
        invalid = [None]
        self.assertEqual(variant.native.call_boxed(invalid), (0, None))
        self.assertEqual(invalid, [None])
        self.assertEqual(runner([x]), (x.sin(),))

    def test_dead_input_coalesces_for_a_larger_output(self, device):
        n = 1 << 20

        def boxed(args):
            x = args.pop()
            scalar = x.sum()
            del x
            return (scalar.expand(4 * n).clone(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(2):
            runner([torch.ones(n, device=device)])
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        args = [torch.ones(n, device=device)]
        ptr = args[0].data_ptr()
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        (out,) = runner(args)
        peak = torch.cuda.max_memory_allocated(device) - before
        self.assertEqual(args, [])
        self.assertEqual(out.data_ptr(), ptr)
        self.assertEqual(out, torch.full_like(out, n))
        self.assertLessEqual(peak, (16 - 4 + 2) << 20)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_scratch_fallback_preserves_later_input_reads(self, device):
        mib = 1 << 20
        nx, nz = 48 * mib, 64 * mib

        def boxed(args):
            x, z = args
            args.clear()
            a = x.sin()
            b = a.cos()
            del a
            c = z.sin()
            return b, c, x.sum()

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(2):
            runner([torch.ones(nx, device=device), torch.ones(nz, device=device)])
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        args = [torch.ones(nx, device=device), torch.ones(nz, device=device)]
        other_stream = torch.cuda.Stream(device=device)
        # Reclaimable bytes on another stream cannot satisfy this run's requests.
        with torch.cuda.stream(other_stream):
            torch.empty(40 * mib, device=device)
        torch.cuda.synchronize(device)
        cap = torch.cuda.memory_reserved(device) + 512 * mib
        total = torch.cuda.get_device_properties(device).total_memory
        retries = torch.cuda.memory_stats(device)["num_alloc_retries"]
        buffered = torch._C._host_trace_buffered_runs()
        fraction = torch.cuda.get_per_process_memory_fraction(device)
        torch.cuda.set_per_process_memory_fraction(cap / total, device)
        try:
            _, _, actual = runner(args)
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.set_per_process_memory_fraction(fraction, device)
        self.assertEqual(args, [])
        self.assertEqual(
            torch.cuda.memory_stats(device)["num_alloc_retries"], retries + 1
        )
        self.assertEqual(torch._C._host_trace_buffered_runs(), buffered + 1)
        self.assertEqual(actual, torch.tensor(float(nx), device=device))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_reclaimed_input_aborts_before_graph_launch(self, device):
        mib = 1 << 20
        n = 48 * mib

        def boxed(args):
            x = args.pop()
            scalar = x.sum()
            a = x.sin()
            del x
            return a, torch.ones(64 * mib, device=device), scalar

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(2):
            runner([torch.ones(n, device=device)])
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        args = [torch.ones(n, device=device)]
        cap = torch.cuda.memory_reserved(device) + 384 * mib
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = torch.cuda.get_per_process_memory_fraction(device)
        replays = counters["inductor"]["cudagraph_runtime_replays"]
        retries = torch.cuda.memory_stats(device)["num_alloc_retries"]
        torch.cuda.set_per_process_memory_fraction(cap / total, device)
        try:
            with self.assertRaisesRegex(
                RuntimeError, "allocator released a cached segment"
            ):
                runner(args)
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.set_per_process_memory_fraction(fraction, device)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], replays)
        self.assertEqual(
            torch.cuda.memory_stats(device)["num_alloc_retries"], retries + 1
        )
        self.assertEqual(args, [])
        self.assertEqual(torch.ones(4, device=device).sum(), 4)
        args = [torch.ones(n, device=device)]
        output, filled, scalar = runner(args)
        self.assertEqual(args, [])
        self.assertEqual(output, torch.ones_like(output).sin())
        self.assertEqual(filled, torch.ones_like(filled))
        self.assertEqual(scalar, float(n))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], replays + 1)

    def test_recorded_consumer_stream_preserves_input(self, device):
        n = 1 << 20

        def boxed(args):
            x = args.pop()
            torch.cuda._sleep(200_000_000)
            return (x + 1,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(2):
            runner([torch.ones(n, device=device)])
        torch.cuda.synchronize(device)
        producer = torch.cuda.Stream(device=device)
        consumer = torch.cuda.current_stream(device)
        with torch.cuda.stream(producer):
            args = [torch.ones(n, device=device)]
        ptr = args[0].data_ptr()
        consumer.wait_stream(producer)
        args[0].record_stream(consumer)
        (actual,) = runner(args)
        time.sleep(0.01)
        with torch.cuda.stream(producer):
            replacement = torch.empty(n, device=device)
            replacement.zero_()
        torch.cuda.synchronize(device)
        self.assertNotEqual(replacement.data_ptr(), ptr)
        self.assertEqual(actual, torch.full_like(actual, 2))

    def test_capture_input_aliases(self, device):
        x = torch.randn(64, device=device)
        inputs = [x[4:], x[:32]]
        copied = _placeholder_inputs(inputs)
        self.assertNotEqual(
            copied[0].untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
        )
        self.assertEqual(
            copied[0].untyped_storage().data_ptr(),
            copied[1].untyped_storage().data_ptr(),
        )
        self.assertEqual(_key(copied), _key(inputs))
        self.assertNotEqual(_key([inputs[0], inputs[1].clone()]), _key(inputs))

    @parametrize("set_to_none", [False, True])
    def test_compiled_adam_training(self, device, set_to_none):
        model = torch.nn.Linear(16, 16).to(device)
        reference = deepcopy(model)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.01, foreach=True, capturable=True
        )
        reference_optimizer = torch.optim.Adam(
            reference.parameters(), lr=0.01, foreach=True, capturable=True
        )
        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
        }
        compiled = torch.compile(model, fullgraph=True, options=options)
        compiled_step = torch.compile(optimizer.step, options=options)
        for step in range(8):
            optimizer.zero_grad(set_to_none=set_to_none)
            reference_optimizer.zero_grad(set_to_none=set_to_none)
            value = torch.randn(8, 16, device=device, requires_grad=True)
            expected_value = value.detach().clone().requires_grad_()
            counts = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(value)
            expected = reference(expected_value)
            self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
            actual.square().mean().backward()
            expected.square().mean().backward()
            self.assertEqual(value.grad, expected_value.grad, atol=1e-5, rtol=1e-5)
            self.assertEqual(
                [p.grad for p in model.parameters()],
                [p.grad for p in reference.parameters()],
                atol=1e-5,
                rtol=1e-5,
            )
            optimizer_replays = counters["inductor"]["cudagraph_runtime_replays"]
            compiled_step()
            reference_optimizer.step()
            self.assertEqual(
                model.state_dict(), reference.state_dict(), atol=1e-5, rtol=1e-5
            )
            self.assertEqual(
                optimizer.state_dict(),
                reference_optimizer.state_dict(),
                atol=1e-5,
                rtol=1e-5,
            )
            for state in optimizer.state.values():
                self.assertEqual(state["step"].item(), step + 1)
            if step >= 5:
                self.assertGreater(
                    optimizer_replays, counts["cudagraph_runtime_replays"]
                )
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    optimizer_replays,
                )
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], counts[key])

    @parametrize("backward", [False, True])
    def test_qat_observer_state_and_replay(self, device, backward):
        from torch.ao.quantization import FusedMovingAvgObsFakeQuantize

        observer = FusedMovingAvgObsFakeQuantize(averaging_constant=0.25).to(device)
        reference = deepcopy(observer)

        def fn(value, module):
            return module(value + 1) * 2

        compiled = torch.compile(
            fn,
            options={
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            },
        )
        retained = []
        outputs = []
        for step in range(8):
            enabled = step not in (3, 4)
            observer.observer_enabled.fill_(enabled)
            reference.observer_enabled.fill_(enabled)
            value = torch.linspace(-1 - step, 2 + step, 128, device=device)
            value = value.view(8, 16).requires_grad_(backward)
            expected_value = value.detach().clone().requires_grad_(backward)
            counts = counters["inductor"].copy()
            graphs = counters["stats"]["unique_graphs"]
            actual = compiled(value, observer)
            expected = fn(expected_value, reference)
            self.assertEqual(actual, expected)
            self.assertEqual(observer.state_dict(), reference.state_dict())
            if backward:
                actual.sum().backward()
                expected.sum().backward()
                self.assertEqual(value.grad, expected_value.grad)
            retained.append((value, expected_value))
            retained[:] = retained[-2:]
            outputs.append((actual.detach(), expected.detach().clone()))
            if step >= 4:
                self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                for name in ("captures", "direct_calls", "declines"):
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key], counts[key])
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_replays"],
                    counts["cudagraph_runtime_replays"],
                )
        for actual, expected in outputs:
            self.assertEqual(actual, expected)

    def test_short_packed_kernel_arguments(self, device):
        from cuda.bindings import driver

        from torch.cuda._utils import _check_cuda_bindings_driver

        ptx = b"""
.version 7.0
.target sm_75
.address_size 64
.visible .entry marker(.param .u32 value) { ret; }
.visible .entry copy_packed(.param .align 8 .b8 args[4096]) {
    .reg .b64 src, dst, offset;
    .reg .b32 lane;
    .reg .f32 value;
    ld.param.u64 src, [args];
    ld.param.u64 dst, [args+8];
    mov.u32 lane, %tid.x;
    mul.wide.u32 offset, lane, 4;
    add.u64 src, src, offset;
    add.u64 dst, dst, offset;
    ld.global.f32 value, [src];
    add.f32 value, value, 0f3f800000;
    st.global.f32 [dst], value;
    ret;
}
"""
        with torch.cuda.device(device), DeterministicGuard(False):
            torch.empty(0, device=device)
            module = _check_cuda_bindings_driver(driver.cuModuleLoadData(ptx))
            runner = None
            try:
                marker = _check_cuda_bindings_driver(
                    driver.cuModuleGetFunction(module, b"marker")
                )
                function = _check_cuda_bindings_driver(
                    driver.cuModuleGetFunction(module, b"copy_packed")
                )
                self.assertEqual(
                    _check_cuda_bindings_driver(driver.cuFuncGetParamInfo(marker, 0)),
                    (0, 4),
                )
                self.assertEqual(
                    _check_cuda_bindings_driver(driver.cuFuncGetParamInfo(function, 0)),
                    (0, 4096),
                )

                def boxed(inputs):
                    (value,) = inputs
                    inputs.clear()
                    output = torch.empty_like(value)
                    scalar = ctypes.c_uint32(1)
                    arguments = (ctypes.c_void_p * 1)(ctypes.addressof(scalar))
                    stream = torch.cuda.current_stream().cuda_stream
                    _check_cuda_bindings_driver(
                        driver.cuLaunchKernel(
                            marker,
                            1,
                            1,
                            1,
                            1,
                            1,
                            1,
                            0,
                            stream,
                            ctypes.addressof(arguments),
                            0,
                        )
                    )
                    payload = (ctypes.c_uint64 * 2)(value.data_ptr(), output.data_ptr())
                    size = ctypes.c_size_t(ctypes.sizeof(payload))
                    extra = (ctypes.c_void_p * 5)(
                        2, ctypes.addressof(size), 1, ctypes.addressof(payload), 0
                    )
                    _check_cuda_bindings_driver(
                        driver.cuLaunchKernel(
                            function,
                            1,
                            1,
                            1,
                            32,
                            1,
                            1,
                            0,
                            stream,
                            0,
                            ctypes.addressof(extra),
                        )
                    )
                    return (output,)

                original = torch._C._cuda_graph_runtime_nodes
                images = []

                def inspect(graph):
                    nodes = original(graph)
                    # Put the four-byte argument first to exercise alignment padding.
                    order = sorted(
                        range(len(nodes)), key=lambda i: nodes[i].get("packed", False)
                    )
                    positions = {old: new for new, old in enumerate(order)}
                    nodes = [
                        dict(
                            nodes[i],
                            dependencies=[
                                positions[j] for j in nodes[i]["dependencies"]
                            ],
                        )
                        for i in order
                    ]
                    images.append(
                        [
                            (node["packed"], tuple(map(len, node["images"])))
                            for node in nodes
                            if node["kind"] == "kernel"
                        ]
                    )
                    return nodes

                retained = []
                runner = _Installation(boxed, torch.device(device).index, strict=True)
                with mock.patch.object(torch._C, "_cuda_graph_runtime_nodes", inspect):
                    for step in range(5):
                        value = (
                            torch.arange(32, device=device, dtype=torch.float32) + step
                        )
                        (actual,) = runner([value])
                        self.assertEqual(actual, value + 1)
                        retained.append((value, actual))
                self.assertEqual(images, [[(False, (4,)), (True, (16,))]] * 2)
                for value, actual in retained:
                    self.assertEqual(actual, value + 1)
                self.assertEqual(len({value.data_ptr() for value, _ in retained}), 5)
                self.assertEqual(len({output.data_ptr() for _, output in retained}), 5)
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_direct_calls"], 1
                )
                self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
                self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 4)
            finally:
                torch.cuda.synchronize(device)
                del runner
                _check_cuda_bindings_driver(driver.cuModuleUnload(module))

    def test_external_event_ordering(self, device):
        ready = torch.cuda.Event(external=True)
        finished = torch.cuda.Event(external=True)
        producer = torch.cuda.Stream(device=device)

        def boxed(args):
            (x,) = args
            args.clear()
            ready.wait()
            output = x + 1
            finished.record()
            return (output,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        graph_nodes = torch._C._cuda_graph_runtime_nodes
        kinds = set()

        def inspect_nodes(graph):
            nodes = graph_nodes(graph)
            kinds.update(node["kind"] for node in nodes)
            return nodes

        retained = []
        with mock.patch.object(
            torch._C, "_cuda_graph_runtime_nodes", side_effect=inspect_nodes
        ):
            for value in range(4):
                x = torch.empty(1024, device=device)
                producer.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(producer):
                    torch.cuda._sleep(5_000_000)
                    x.fill_(value)
                    ready.record()
                (actual,) = runner([x])
                finished.synchronize()
                self.assertEqual(actual, torch.full_like(actual, value + 1))
                retained.append(actual)
        self.assertTrue({"event_wait", "event_record"} <= kinds)
        for value, actual in enumerate(retained):
            self.assertEqual(actual, torch.full_like(actual, value + 1))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)

    @parametrize("upload", ["captured", "eager_sync", "eager_event"])
    @parametrize("api", ["runtime", "driver", "driver_default"])
    def test_host_workspace_indirection(self, device, upload, api):
        try:
            import cupti  # noqa: F401
        except ImportError:
            self.skipTest("requires optional cupti-python")

        import triton
        import triton.language as tl

        from cuda.bindings import driver, runtime

        from torch.cuda._utils import _check_cuda_bindings, _check_cuda_bindings_driver

        @triton.jit
        def read_workspace(workspace, output, N: tl.constexpr):
            table = workspace.to(tl.pointer_type(tl.uint64))
            source = tl.load(table).to(tl.pointer_type(tl.float32))
            bias = tl.load(table + 1).to(tl.float32)
            offsets = tl.arange(0, 256)
            value = tl.load(source + offsets, offsets < N, 0)
            tl.store(output + offsets, value + bias, offsets < N)

        eager = upload != "captured"
        host = torch.empty(64, dtype=torch.uint8, pin_memory=True)
        canary = torch.empty(8, dtype=torch.uint8, pin_memory=True)
        side = torch.cuda.Stream(device=device)
        ready = torch.cuda.Event(external=True)
        ready.record(side)
        external = int(_check_cuda_bindings(runtime.cudaMalloc(64))) if eager else None

        def boxed(args):
            (x,) = args
            args.clear()
            workspace = (
                external if eager else torch.empty(64, dtype=torch.uint8, device=device)
            )
            address = workspace if eager else workspace.data_ptr()
            image = struct.pack("<QQ", x.data_ptr(), 17) + bytes(48)
            ctypes.memmove(host.data_ptr(), image, len(image))
            stream = side if eager else torch.cuda.current_stream(device)
            previous = None
            if eager:
                previous = _check_cuda_bindings(
                    runtime.cudaThreadExchangeStreamCaptureMode(
                        runtime.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
                    )
                )
            try:
                if api == "driver_default":
                    _check_cuda_bindings_driver(
                        driver.cuMemcpyAsync(
                            address, host.data_ptr(), 64, stream.cuda_stream
                        )
                    )
                elif api == "driver":
                    _check_cuda_bindings_driver(
                        driver.cuMemcpyHtoDAsync(
                            address, host.data_ptr(), 64, stream.cuda_stream
                        )
                    )
                else:
                    _check_cuda_bindings(
                        runtime.cudaMemcpyAsync(
                            address,
                            host.data_ptr(),
                            64,
                            runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
                            stream.cuda_stream,
                        )
                    )
                if upload == "eager_event":
                    _check_cuda_bindings(
                        runtime.cudaEventRecord(ready.cuda_event, side.cuda_stream)
                    )
                    torch.cuda.current_stream(device).wait_event(ready)
                elif eager:
                    side.synchronize()
            finally:
                if previous is not None:
                    _check_cuda_bindings(
                        runtime.cudaThreadExchangeStreamCaptureMode(previous)
                    )
            output = torch.empty_like(x)
            read_workspace[(1,)](workspace, output, x.numel())
            return (output,)

        runner = _Installation(
            boxed, torch.device(device).index, strict=True, indirect_pointers=True
        )
        try:
            (warmup,) = runner([torch.ones(267, device=device)[11:]])
            self.assertEqual(warmup, torch.full_like(warmup, 18))
            inputs, outputs = [], []
            for value in range(16):
                x = torch.full((267,), value, device=device, dtype=torch.float32)[11:]
                inputs.append(x)
                outputs.append(runner([x])[0])
                if value == 0:
                    ctypes.memset(host.data_ptr(), 0xA5, 64)
                    if eager:
                        _check_cuda_bindings(
                            runtime.cudaMemsetAsync(
                                external + 16,
                                0x5A,
                                8,
                                torch.cuda.current_stream(device).cuda_stream,
                            )
                        )
            if eager:
                _check_cuda_bindings(
                    runtime.cudaMemcpyAsync(
                        canary.data_ptr(),
                        external + 16,
                        8,
                        runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                        torch.cuda.current_stream(device).cuda_stream,
                    )
                )
            torch.cuda.synchronize(device)
            for value, output in enumerate(outputs):
                self.assertEqual(output, torch.full_like(output, value + 17))
            if eager:
                self.assertEqual(canary, torch.full_like(canary, 0x5A))
            self.assertEqual(len({x.data_ptr() for x in inputs}), 16)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 16)
        finally:
            torch.cuda.synchronize(device)
            runner = None
            reset_cudagraph_runtime()
            if external is not None:
                _check_cuda_bindings(runtime.cudaFree(external))

    @parametrize("captured", [False, True])
    @parametrize("queued", [False, True])
    def test_host_workspace_output_indirection(self, device, captured, queued):
        try:
            import cupti  # noqa: F401
        except ImportError:
            self.skipTest("requires optional cupti-python")

        import triton
        import triton.language as tl

        from cuda.bindings import runtime

        from torch.cuda._utils import _check_cuda_bindings

        @triton.jit
        def copy_indirect(workspace, N: tl.constexpr):
            table = workspace.to(tl.pointer_type(tl.uint64))
            source = tl.load(table).to(tl.pointer_type(tl.float32))
            target = tl.load(table + 1).to(tl.pointer_type(tl.float32))
            offsets = tl.arange(0, 256)
            values = tl.load(source + offsets, offsets < N, 0)
            tl.store(target + offsets, values * 2 + 3, offsets < N)

        host = torch.empty(16, dtype=torch.uint8, pin_memory=True)
        side = torch.cuda.Stream(device=device)
        external = (
            None if captured else int(_check_cuda_bindings(runtime.cudaMalloc(16)))
        )

        def boxed(args):
            (x,) = args
            args.clear()
            output = torch.empty(x.numel() + 32, device=device)[16:-16]
            workspace = (
                torch.empty(16, dtype=torch.uint8, device=device)
                if captured
                else external
            )
            image = struct.pack("<QQ", x.data_ptr(), output.data_ptr())
            ctypes.memmove(host.data_ptr(), image, len(image))
            stream = torch.cuda.current_stream(device) if captured else side
            previous = None
            if not captured:
                previous = _check_cuda_bindings(
                    runtime.cudaThreadExchangeStreamCaptureMode(
                        runtime.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
                    )
                )
            try:
                _check_cuda_bindings(
                    runtime.cudaMemcpyAsync(
                        workspace.data_ptr() if captured else workspace,
                        host.data_ptr(),
                        16,
                        runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
                        stream.cuda_stream,
                    )
                )
                if not captured:
                    side.synchronize()
            finally:
                if previous is not None:
                    _check_cuda_bindings(
                        runtime.cudaThreadExchangeStreamCaptureMode(previous)
                    )
            copy_indirect[(1,)](workspace, x.numel())
            return (output,)

        runner = _Installation(
            boxed, torch.device(device).index, strict=True, indirect_pointers=True
        )
        retained = []
        pending = None
        try:
            for value in range(6):
                if queued and value == 2:
                    torch.cuda._sleep(1_000_000_000)
                    pending = torch.cuda.Event()
                    pending.record()
                x = torch.full((267,), value, device=device, dtype=torch.float32)[11:]
                (output,) = runner([x])
                if not queued or value < 2:
                    self.assertEqual(output, torch.full_like(output, value * 2 + 3))
                self.assertEqual(output.storage_offset(), 16)
                retained.append((x, output))
                ctypes.memset(host.data_ptr(), 0xA5, 16)
            if pending is not None:
                self.assertFalse(pending.query())
                pending.synchronize()
            self.assertEqual(len({x.data_ptr() for x, _ in retained}), 6)
            for value, (_, output) in enumerate(retained):
                self.assertEqual(output, torch.full_like(output, value * 2 + 3))
            self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
            self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 5)
        finally:
            torch.cuda.synchronize(device)
            runner = None
            reset_cudagraph_runtime()
            if external is not None:
                _check_cuda_bindings(runtime.cudaFree(external))

    def test_indirect_input_lifetime(self, device):
        import triton
        import triton.language as tl

        @triton.jit
        def write_pointer(x, table):
            tl.store(table, x.to(tl.uint64))

        @triton.jit
        def read_pointer(table, scratch, out, n: tl.constexpr, block: tl.constexpr):
            offset = tl.program_id(0) * block + tl.arange(0, block)
            x = tl.load(table).to(tl.pointer_type(tl.float32))
            value = tl.load(x + offset, offset < n, 0) + tl.load(
                scratch + offset, offset < n, 0
            )
            tl.store(out + offset, value, offset < n)

        def boxed(args):
            (x,) = args
            args.clear()
            table = torch.empty((), dtype=torch.uint64, device=device)
            write_pointer[(1,)](x, table)
            scratch = torch.empty_like(x)
            scratch.fill_(9)
            out = torch.empty_like(x)
            read_pointer[(triton.cdiv(x.numel(), 256),)](
                table, scratch, out, x.numel(), 256
            )
            del x, table, scratch
            tail = torch.empty_like(out)
            tail.fill_(4)
            return (out + tail,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for value in (2, 3, 4):
            (actual,) = runner(
                [torch.full((65536,), value, dtype=torch.float32, device=device)]
            )
            self.assertEqual(actual, torch.full_like(actual, value + 13))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    @parametrize("dtype", [torch.int64, torch.float32])
    def test_cpu_scalar_specializations(self, device, dtype):
        def boxed(args):
            x, scalar = args
            args.clear()
            return (x * scalar.item(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for value in (2, 2, 2, 3, 3, 3):
            x = torch.randn(1024, device=device)
            scalar = torch.tensor(value, dtype=dtype)
            self.assertEqual(runner([x, scalar]), (x * value,))
            self.assertEqual(scalar, torch.tensor(value, dtype=dtype))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 4)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 4)

    def test_cpu_scalar_bits_and_placeholder_aliases(self, device):
        self.assertNotEqual(_key([torch.tensor(0.0)]), _key([torch.tensor(-0.0)]))
        scalar = torch.tensor(float("nan"))
        self.assertEqual(_key([scalar]), _key([scalar]))
        storage = torch.tensor([2, 3])
        inputs = [storage[0], storage[1], storage[0]]
        copied = _placeholder_inputs(inputs)
        self.assertEqual(_key(copied), _key(inputs))
        self.assertEqual(copied, inputs)
        self.assertNotEqual(
            copied[0].untyped_storage().data_ptr(), storage.untyped_storage().data_ptr()
        )
        self.assertEqual(
            copied[0].untyped_storage()._cdata, copied[1].untyped_storage()._cdata
        )
        with self.assertRaisesRegex(CaptureDeclined, "device=cpu"):
            _key([storage])

    def test_cpu_scalar_mutation_declines_before_real_execution(self, device):
        def boxed(args):
            x, scalar = args
            args.clear()
            scalar.add_(1)
            return (x * scalar.item(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        x = torch.ones(1024, device=device)
        scalar = torch.tensor(0)
        self.assertEqual(runner([x, scalar]), (x,))
        self.assertEqual(scalar, torch.tensor(1))
        scalar = torch.tensor(0)
        with self.assertRaisesRegex(CaptureDeclined, "mutated a CPU scalar"):
            runner([x, scalar])
        self.assertEqual(scalar, torch.tensor(0))

    @parametrize("gc_enabled", [False, True])
    @parametrize("freeze_gc", [False, True])
    def test_cyclic_triton_module_retained_through_capture(
        self, device, gc_enabled, freeze_gc
    ):
        if freeze_gc and gc.get_freeze_count():
            self.skipTest("cannot restore a preexisting frozen generation")
        import triton
        import triton.language as tl
        from triton.compiler.compiler import CompiledKernel

        @triton.jit
        def unused_kernel(value):
            tl.store(value, 1.0)

        @triton.jit
        def used_kernel(value, output, size: tl.constexpr):
            offsets = tl.arange(0, size)
            tl.store(output + offsets, tl.load(value + offsets))

        compiled = torch.compile(
            lambda value: value.sin() + 1,
            options={"triton.cudagraphs": False, "triton.cudagraph_runtime": False},
        )
        kernel = unused_kernel[(1,)](torch.empty(1, device=device))
        torch.cuda.synchronize()
        victim_id = id(kernel)
        pending = [kernel]
        reference = weakref.ref(kernel)
        unused_kernel.device_caches.clear()
        del kernel
        finalized, collections = [], []
        original_delete = CompiledKernel.__del__

        @torch._dynamo.disable
        def delete(kernel):
            if id(kernel) == victim_id:
                finalized.append(torch.cuda.is_current_stream_capturing())
            original_delete(kernel)

        @torch._dynamo.disable
        def collection(phase, info):
            if phase == "start":
                collections.append(torch.cuda.is_current_stream_capturing())

        def boxed(inputs):
            value = inputs[0]
            inputs.clear()
            if pending and torch.cuda.is_current_stream_capturing():
                cycle = [pending.pop()]
                cycle.append(cycle)
                del cycle
                gc.set_threshold(1, 1, 1)
                for _ in range(1000):
                    cycle = []
                    cycle.append(cycle)
            intermediate = compiled(value)
            output = torch.empty_like(intermediate)
            used_kernel[(1,)](intermediate, output, intermediate.numel())
            return (output,)

        enabled, threshold = gc.isenabled(), gc.get_threshold()
        try:
            if freeze_gc:
                gc.freeze()
            if gc_enabled:
                gc.enable()
            else:
                gc.disable()
            gc.callbacks.append(collection)
            with mock.patch.object(CompiledKernel, "__del__", delete):
                runner = _Installation(boxed, torch.device(device).index, strict=True)
                for index in range(6):
                    value = torch.linspace(-1, 1, 1024, device=device) + index
                    self.assertEqual(runner([value]), (value.sin() + 1,))
                    self.assertEqual(gc.isenabled(), gc_enabled)
                gc.collect()
                self.assertIsNone(reference())
                self.assertEqual(finalized, [False])
                variant = next(iter(runner.local.cache.variants.values()))
                self.assertTrue(variant.kernels)
                self.assertNotIn(victim_id, [id(kernel) for kernel in variant.kernels])
                if gc_enabled and not gc.get_freeze_count():
                    self.assertIn(True, collections)
                if freeze_gc:
                    self.assertNotIn(True, collections)
                self.assertEqual(
                    counters["inductor"]["cudagraph_runtime_direct_calls"], 1
                )
                self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
                self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 5)
                self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
        finally:
            gc.callbacks.remove(collection)
            gc.set_threshold(*threshold)
            if freeze_gc:
                gc.unfreeze()
            if enabled:
                gc.enable()
            else:
                gc.disable()

    @parametrize("donate", [False, True])
    def test_direct_warmup_and_placeholder_captures(self, device, donate):
        calls = []

        def boxed(args):
            state, view, temporary = args
            args.clear()
            calls.append((torch.cuda.is_current_stream_capturing(), state.data_ptr()))
            view.add_(1)
            if donate:
                torch.sin(state, out=temporary)
                output = temporary
            else:
                output = state.sin()
            return output, view, state

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        retained = []
        first_pointer = None
        for step in range(3):
            state = torch.arange(8, dtype=torch.float32, device=device)
            view = state[1:5]
            temporary = torch.empty_like(state)
            if step == 0:
                first_pointer = state.data_ptr()
            expected = state.clone()
            expected[1:5].add_(1)
            args = [state, view, temporary]
            output, alias, base = runner(args)
            self.assertEqual(args, [])
            self.assertEqual(state, expected)
            self.assertEqual(output, expected.sin())
            self.assertEqual(alias, expected[1:5])
            self.assertEqual(
                base.untyped_storage().data_ptr(), state.untyped_storage().data_ptr()
            )
            self.assertEqual(
                alias.untyped_storage().data_ptr(), state.untyped_storage().data_ptr()
            )
            if donate:
                self.assertEqual(output.data_ptr(), temporary.data_ptr())
            retained.append((output, output.clone()))
            self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
            self.assertEqual(
                counters["inductor"]["cudagraph_runtime_captures"],
                0 if step == 0 else 2,
            )
            self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], step)
            if step == 0:
                self.assertEqual(calls, [(False, first_pointer)])
        self.assertEqual([capturing for capturing, _ in calls], [False, True, True])
        self.assertEqual(calls[2][1] - calls[1][1], 256)
        for output, saved in retained:
            self.assertEqual(output, saved)

    def test_warmup_is_per_specialization(self, device):
        calls = []

        def boxed(args):
            x = args.pop()
            calls.append((x.numel(), torch.cuda.is_current_stream_capturing()))
            return (x.sin(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for step, size in enumerate((16, 32, 16, 32, 16, 32)):
            x = torch.randn(size, device=device)
            self.assertEqual(runner([x]), (x.sin(),))
            self.assertEqual(
                counters["inductor"]["cudagraph_runtime_direct_calls"], min(step + 1, 2)
            )
            self.assertEqual(
                counters["inductor"]["cudagraph_runtime_replays"], max(0, step - 1)
            )
        self.assertEqual(
            calls,
            [(16, False), (32, False), (16, True), (16, True), (32, True), (32, True)],
        )

    def test_rng_direct_invocation_and_capture_preservation(self, device):
        def boxed(args):
            x = args.pop()
            x.add_(torch.rand_like(x))
            return (x,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        torch.manual_seed(123)
        expected = []
        states = []
        for _ in range(3):
            expected.append(boxed([torch.zeros(64, device=device)]))
            states.append(torch.cuda.get_rng_state(device))
        torch.manual_seed(123)
        for step in range(3):
            actual = runner([torch.zeros(64, device=device)])
            self.assertEqual(actual, expected[step], atol=0, rtol=0)
            self.assertEqual(torch.cuda.get_rng_state(device), states[step])
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    @parametrize("failure", ["first_capture", "second_capture", "build_variant"])
    def test_capture_failure_fallback_preserves_rng_and_mutations(
        self, device, failure
    ):
        captures = 0
        failed_capture = {"first_capture": 1, "second_capture": 2}.get(failure)

        def boxed(args):
            nonlocal captures
            x = args.pop()
            x.add_(torch.rand_like(x))
            if torch.cuda.is_current_stream_capturing():
                captures += 1
                if captures == failed_capture:
                    raise CaptureDeclined("injected capture failure")
            return x, x[1:]

        torch.manual_seed(123)
        expected, states = [], []
        for _ in range(4):
            expected.append(boxed([torch.zeros(64, device=device)]))
            states.append(torch.cuda.get_rng_state(device))
        torch.manual_seed(123)
        runner = _Installation(boxed, torch.device(device).index, strict=False)
        builder = (
            {"side_effect": CaptureDeclined("injected variant failure")}
            if failure == "build_variant"
            else {"wraps": _build_variant}
        )
        with mock.patch("torch._inductor.cudagraph_runtime._build_variant", **builder):
            for step in range(4):
                inputs = [torch.zeros(64, device=device)]
                value = inputs[0]
                output, alias = runner(inputs)
                self.assertEqual(inputs, [])
                self.assertIs(output, value)
                self.assertEqual((output, alias), expected[step], atol=0, rtol=0)
                self.assertEqual(
                    alias.untyped_storage()._cdata, value.untyped_storage()._cdata
                )
                self.assertEqual(alias.storage_offset(), 1)
                self.assertEqual(torch.cuda.get_rng_state(device), states[step])
        self.assertEqual(captures, failed_capture or 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 0)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 0)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 1)

    def test_stream_ordering_across_invocations(self, device):
        def boxed(args):
            x = args.pop()
            x.add_(1)
            return (x.sin(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        x = torch.zeros(64, device=device)
        first, second = (torch.cuda.Stream(device=device) for _ in range(2))
        first.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(first):
            a = runner([x])
        with torch.cuda.stream(second):
            b = runner([x])
            torch.cuda._sleep(5_000_000)
            x.add_(10)
        with torch.cuda.stream(first):
            c = runner([x])
        torch.cuda.current_stream(device).wait_stream(first)
        for actual, value in zip((a, b, c), (1, 2, 13)):
            self.assertEqual(actual, (torch.full_like(x, value).sin(),))

    def test_parallel_capture_branches(self, device):
        side = torch.cuda.Stream(device=device)

        def boxed(args):
            x = args.pop()
            current = torch.cuda.current_stream(device)
            a = x.sin()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                b = a.cos()
            c = a.square()
            current.wait_stream(side)
            return (b + c,)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(4):
            x = torch.randn(1 << 18, device=device)
            self.assertEqual(runner([x]), (x.sin().cos() + x.sin().square(),))
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)

    def test_replay_hook_allocations_do_not_reuse_live_storage(self, device):
        def boxed(args):
            x = args.pop()
            return ((x + 1).sin().cos(),)

        runner = _Installation(boxed, torch.device(device).index, strict=True)
        for _ in range(2):
            runner([torch.ones(786_000, device=device)])
        allocations = []

        def hook(graph):
            allocations.append(torch.full((786_000,), 99.0, device=device))

        handle = torch.cuda.graphs.register_graph_replay_start_hook(hook)
        try:
            actual = runner([torch.ones(786_000, device=device)])
        finally:
            handle.remove()
        expected = torch.full((786_000,), 2.0, device=device).sin().cos()
        self.assertEqual(actual, (expected,))
        self.assertEqual(len(allocations), 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 2)

    def test_declined_capture_releases_pools(self, device):
        def fn(x):
            return x.sin() + 1

        pools = {s["segment_pool_id"] for s in torch.cuda.memory_snapshot()}
        with (
            config.patch(
                {
                    "triton.cudagraphs": True,
                    "triton.cudagraph_runtime": True,
                }
            ),
            mock.patch(
                "torch._inductor.cudagraph_runtime._build_variant",
                side_effect=CaptureDeclined("forced decline"),
            ),
        ):
            compiled = torch.compile(fn, fullgraph=True)
            x = torch.randn(1024, device=device)
            self.assertEqual(compiled(x), fn(x))
            self.assertEqual(compiled(x), fn(x))
        after = {s["segment_pool_id"] for s in torch.cuda.memory_snapshot()}
        self.assertEqual(after, pools)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 0)

    def test_training(self, device):
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)
        ).to(device)
        reference = deepcopy(model)
        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(model, fullgraph=True)
            for _ in range(3):
                x = torch.randn(4, 16, device=device)
                actual = compiled(x)
                expected = reference(x)
                self.assertEqual(actual, expected)
                actual.square().sum().backward()
                expected.square().sum().backward()
                self.assertEqual(
                    [p.grad for p in model.parameters()],
                    [p.grad for p in reference.parameters()],
                )
                model.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
        self.assertGreaterEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)

    @parametrize("set_to_none", [False, True])
    def test_training_through_functional_input_gradient(self, device, set_to_none):
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        ).to(device)
        reference = deepcopy(model)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.01, foreach=True, capturable=True
        )
        reference_optimizer = torch.optim.Adam(
            reference.parameters(), lr=0.01, foreach=True, capturable=True
        )

        def forces(module, value):
            return torch.func.grad(lambda inputs: module(inputs).sum())(value)

        retained = []
        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(lambda value: forces(model, value), fullgraph=True)
            for step in range(6):
                optimizer.zero_grad(set_to_none=set_to_none)
                reference_optimizer.zero_grad(set_to_none=set_to_none)
                value = torch.randn(16, 1, device=device)
                before = counters["inductor"].copy()
                actual, expected = compiled(value), forces(reference, value)
                self.assertEqual(actual, expected)
                forward_replays = counters["inductor"]["cudagraph_runtime_replays"]
                actual.square().sum().backward()
                expected.square().sum().backward()
                self.assertEqual(
                    [p.grad for p in model.parameters()],
                    [p.grad for p in reference.parameters()],
                )
                optimizer.step()
                reference_optimizer.step()
                self.assertEqual(model.state_dict(), reference.state_dict())
                self.assertEqual(
                    optimizer.state_dict(), reference_optimizer.state_dict()
                )
                retained.append((actual, expected.detach().clone()))
                if step >= 3:
                    self.assertGreater(
                        forward_replays, before["cudagraph_runtime_replays"]
                    )
                    self.assertGreater(
                        counters["inductor"]["cudagraph_runtime_replays"],
                        forward_replays,
                    )
                    for name in ["direct_calls", "captures", "declines"]:
                        key = "cudagraph_runtime_" + name
                        self.assertEqual(counters["inductor"][key], before[key])
            for actual, expected in retained:
                self.assertEqual(actual, expected)

    @parametrize("partition", [False, True])
    @torch._functorch.config.patch("donated_buffer", True)
    def test_independent_forward_backward_and_partitions(self, device, partition):
        phases = []
        original = RuntimeGraphPolicy.cudagraphify

        def install(policy, model, *args, **kwargs):
            calls = {}

            def tracked(inputs):
                calls.setdefault(_key(inputs), []).append(
                    torch.cuda.is_current_stream_capturing()
                )
                return model(inputs)

            result = original(policy, tracked, *args, **kwargs)
            if isinstance(result, _Installation):
                phases.append(calls)
            return result

        def fn(x, weight):
            y = (x @ weight).relu()
            if partition:
                y = y.cpu().sin().to(x.device)
            else:
                y = y.sin()
            return y.square().sum()

        with (
            config.patch(
                {
                    "graph_partition": partition,
                    "triton.cudagraphs": True,
                    "triton.cudagraph_runtime": True,
                    "triton.cudagraph_runtime_strict": True,
                }
            ),
            mock.patch.object(RuntimeGraphPolicy, "cudagraphify", install),
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for step in range(3):
                inputs = [
                    torch.randn(16, 16, device=device, requires_grad=True)
                    for _ in range(2)
                ]
                reference = [x.detach().clone().requires_grad_() for x in inputs]
                actual, expected = compiled(*inputs), fn(*reference)
                self.assertEqual(actual, expected)
                actual.backward()
                expected.backward()
                self.assertEqual([x.grad for x in inputs], [x.grad for x in reference])
                self.assertGreaterEqual(len(phases), 4 if partition else 2)
                for specializations in phases:
                    for calls in specializations.values():
                        self.assertEqual(
                            calls, [False] if len(calls) == 1 else [False, True, True]
                        )
                    if step == 0:
                        self.assertEqual(list(specializations.values()), [[False]])
                    if step == 2:
                        self.assertIn([False, True, True], specializations.values())
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)

    @parametrize("set_to_none", [False, True])
    def test_replay_with_eager_sparse_gradients(self, device, set_to_none):
        embedding = torch.nn.EmbeddingBag(64, 16, mode="sum", sparse=True).to(device)
        reference = deepcopy(embedding)
        optimizer = torch.optim.SGD(embedding.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)

        def loss_fn(value):
            return value.sin().square().sum()

        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(loss_fn, fullgraph=True)
            replays = 0
            for step in range(4):
                indices = (torch.arange(12, device=device) + step) % 7
                offsets = torch.tensor([0, 4, 8], device=device)
                optimizer.zero_grad(set_to_none=set_to_none)
                reference_optimizer.zero_grad(set_to_none=set_to_none)
                actual = compiled(embedding(indices, offsets))
                expected = loss_fn(reference(indices, offsets))
                self.assertEqual(actual, expected)
                actual.backward()
                expected.backward()
                self.assertTrue(embedding.weight.grad.is_sparse)
                self.assertEqual(
                    embedding.weight.grad.to_dense(), reference.weight.grad.to_dense()
                )
                optimizer.step()
                reference_optimizer.step()
                self.assertEqual(embedding.weight, reference.weight)
                current = counters["inductor"]["cudagraph_runtime_replays"]
                if step:
                    self.assertGreater(current, replays)
                replays = current
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
        self.assertGreater(counters["inductor"]["cudagraph_runtime_captures"], 0)
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)

    @parametrize("dims", [(-1,), (-2, -1)])
    def test_fft_preserves_output_views_and_retained_results(self, device, dims):
        def fn(x):
            output = torch.fft.fftn(x, dim=dims)
            return output, output.real

        retained = []
        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(4):
                x = torch.randn(2, 32, 64, device=device)
                actual = compiled(x)
                expected = fn(x)
                self.assertEqual(actual, expected)
                self.assertEqual(
                    actual[0].untyped_storage()._cdata,
                    actual[1].untyped_storage()._cdata,
                )
                retained.append((actual, expected))
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_direct_calls"], 1)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_captures"], 2)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_replays"], 3)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)

    @parametrize("channels_last", [False, True])
    def test_batch_norm_training_buffers_advance_once(self, device, channels_last):
        model = torch.nn.BatchNorm2d(8, momentum=0.1).to(device)
        reference = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        memory_format = (
            torch.channels_last if channels_last else torch.contiguous_format
        )
        retained = []
        with config.patch(
            {
                "graph_partition": True,
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(model, fullgraph=True)
            for step in range(8):
                value = torch.randn(4, 8, 8, 8, device=device)
                value = value.contiguous(memory_format=memory_format).requires_grad_()
                expected_input = value.detach().clone().requires_grad_()
                gradient = torch.randn_like(value)
                optimizer.zero_grad(set_to_none=True)
                reference_optimizer.zero_grad(set_to_none=True)
                before = counters["inductor"].copy()
                graphs = counters["stats"]["unique_graphs"]
                actual = compiled(value)
                expected = reference(expected_input)
                self.assertEqual(actual, expected)
                self.assertEqual(model.state_dict(), reference.state_dict())
                self.assertEqual(model.num_batches_tracked.item(), step + 1)
                actual.backward(gradient)
                expected.backward(gradient)
                self.assertEqual(value.grad, expected_input.grad)
                self.assertEqual(
                    [parameter.grad for parameter in model.parameters()],
                    [parameter.grad for parameter in reference.parameters()],
                )
                optimizer.step()
                reference_optimizer.step()
                self.assertEqual(model.state_dict(), reference.state_dict())
                retained.append((actual.detach(), expected.detach().clone()))
                if step >= 4:
                    for name in ["direct_calls", "captures", "declines"]:
                        key = "cudagraph_runtime_" + name
                        self.assertEqual(counters["inductor"][key], before[key])
                    self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                    key = "cudagraph_runtime_replays"
                    self.assertGreater(counters["inductor"][key], before[key])
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
        self.assertGreater(counters["inductor"]["cudagraph_runtime_captures"], 0)
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)

    def test_plain_cudagraph_replay(self, device):
        x = torch.randn(1024, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = x.sin()
        graph.replay()
        self.assertEqual(output, x.sin())
        x.add_(1)
        graph.replay()
        self.assertEqual(output, x.sin())

    def test_matmul(self, device):
        def fn(x, y):
            return (x @ y).relu()

        with config.patch(
            {
                "triton.cudagraphs": True,
                "triton.cudagraph_runtime": True,
                "triton.cudagraph_runtime_strict": True,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(3):
                x = torch.randn(64, 64, device=device)
                y = torch.randn_like(x)
                self.assertEqual(compiled(x, y), fn(x, y))
        self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)

    @parametrize("backward", [False, True])
    def test_tf32_attention_with_changing_inputs(self, device, backward):
        def fn(x, wq, wk, wv, wo):
            batch, length, _ = x.shape
            q = torch.nn.functional.linear(x, wq)
            k = torch.nn.functional.linear(x, wk)
            v = torch.nn.functional.linear(x, wv)
            q, k, v = [
                value.view(batch, length, 6, 64).transpose(1, 2) for value in (q, k, v)
            ]
            probabilities = (q @ k.transpose(-1, -2)).softmax(-1)
            value = (probabilities @ v).transpose(1, 2).contiguous()
            value = value.view(batch, length, 384)
            return torch.nn.functional.linear(value, wo).square().mean()

        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
        }
        reference = torch.compile(
            fn,
            fullgraph=True,
            options={"triton.cudagraphs": False, "triton.cudagraph_runtime": False},
        )
        compiled = torch.compile(fn, fullgraph=True, options=options)
        retained = []
        outputs = []
        with tf32_enabled():
            for step in range(8):
                shapes = [(16, 128, 512)] + [(384, 512)] * 3 + [(512, 384)]
                values = [torch.randn(shape, device=device) for shape in shapes]
                for value in values[1:]:
                    value.mul_(0.02)
                values = [value.requires_grad_(backward) for value in values]
                expected_values = [
                    value.detach().clone().requires_grad_(backward) for value in values
                ]
                counts = counters["inductor"].copy()
                graphs = counters["stats"]["unique_graphs"]
                expected = reference(*expected_values)
                actual = compiled(*values)
                self.assertEqual(actual, expected)
                if backward:
                    expected_grads = torch.autograd.grad(expected, expected_values)
                    actual_grads = torch.autograd.grad(actual, values)
                    self.assertEqual(actual_grads, expected_grads, atol=1e-8, rtol=1e-3)
                retained.append(values)
                retained[:] = retained[-2:]
                outputs.append((actual.detach(), expected.detach().clone()))
                if step >= 4:
                    self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                    for name in ("captures", "direct_calls", "declines"):
                        key = "cudagraph_runtime_" + name
                        self.assertEqual(counters["inductor"][key], counts[key])
                    self.assertGreater(
                        counters["inductor"]["cudagraph_runtime_replays"],
                        counts["cudagraph_runtime_replays"],
                    )
        for actual, expected in outputs:
            self.assertEqual(actual, expected)


instantiate_device_type_tests(TestRuntimeGraph, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
