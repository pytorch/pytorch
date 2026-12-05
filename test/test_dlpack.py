# Owner(s): ["module: tests"]

import torch
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import (
    SM80OrLater,
    xfailCUDAIfSM89OrLaterOnWindows,
)
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    dtypes,
    dtypesIfMPS,
    expectedFailureMPS,
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyCUDA,
    onlyNativeDeviceTypes,
    onlyOn,
    onlyXPU,
    skipCUDAIf,
    skipCUDAIfNotRocm,
    skipMeta,
    skipMPS,
)
from torch.testing._internal.common_dtype import (
    all_mps_types_and,
    all_types_and_complex_and,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_JETSON,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_WITH_ROCM,
    TestCase,
    xfailIfTorchDynamo,
)
from torch.utils.dlpack import (
    DLDeviceType,
    from_dlpack,
    ReadOnlyTensorWrapper,
    to_dlpack,
)


# Wraps a tensor, exposing only DLPack methods:
#    - __dlpack__
#    - __dlpack_device__
#
# This is used for guaranteeing we are going through the DLPack method, and not
# something else, e.g.: CUDA array interface, buffer protocol, etc.
class TensorDLPackWrapper:
    def __init__(self, tensor):
        self.tensor = tensor

    def __dlpack__(self, *args, **kwargs):
        return self.tensor.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self, *args, **kwargs):
        return self.tensor.__dlpack_device__(*args, **kwargs)


class TestTorchDlPack(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # These tests exercise the parts of the DLPack protocol that don't depend on
    # where the tensor lives: export rejections, stride handling and the NumPy
    # producer path.

    def test_dlpack_invalid_cpu_stream(self):
        x = make_tensor((5,), dtype=torch.float32, device="cpu")
        with self.assertRaisesRegex(AssertionError, r"stream should be None on cpu."):
            x.__dlpack__(stream=0)

    @parametrize(
        "dl_device_type",
        [
            DLDeviceType.kDLCUDA,
            DLDeviceType.kDLROCM,
            DLDeviceType.kDLOneAPI,
            DLDeviceType.kDLExtDev,
        ],
        name_fn=lambda t: t.name,
    )
    def test_from_dlpack_no_stream_for_foreign_device(self, dl_device_type):
        acc = torch.accelerator.current_accelerator()
        acc_type = None
        if acc is not None:
            try:
                acc_type = torch._C._torchDeviceToDLDevice(acc)[0]
            except BufferError:
                pass  # e.g. HPU has no DLPack device type
        if acc_type == dl_device_type:
            self.skipTest("producer device type is this build's accelerator")

        class DLPackTensor:
            def __init__(self, tensor):
                self.tensor = tensor
                self.kwargs = None

            def __dlpack_device__(self):
                return (dl_device_type, 0)

            def __dlpack__(self, **kwargs):
                self.kwargs = kwargs
                return self.tensor.__dlpack__(
                    **{k: v for k, v in kwargs.items() if k != "stream"}
                )

        x = torch.arange(5)
        producer = DLPackTensor(x)
        self.assertEqual(from_dlpack(producer), x)
        self.assertNotIn("stream", producer.kwargs)

    # TODO: add interchange tests once NumPy 1.22 (dlpack support) is required
    def test_dlpack_export_requires_grad(self):
        x = torch.zeros(10, dtype=torch.float32, requires_grad=True)
        with self.assertRaisesRegex(BufferError, r"require gradient"):
            x.__dlpack__()

    def test_dlpack_export_is_conj(self):
        x = torch.tensor([-1 + 1j, -2 + 2j, 3 - 3j])
        y = torch.conj(x)
        with self.assertRaisesRegex(BufferError, r"conjugate bit"):
            y.__dlpack__()

    def test_dlpack_export_non_strided(self):
        x = torch.sparse_coo_tensor([[0]], [1], size=(1,))
        y = torch.conj(x)
        with self.assertRaisesRegex(BufferError, r"strided"):
            y.__dlpack__()

    def test_dlpack_normalize_strides(self):
        x = torch.rand(16)
        y = x[::3][:1]
        self.assertEqual(y.shape, (1,))
        self.assertEqual(y.stride(), (3,))
        z = from_dlpack(y)
        self.assertEqual(z.shape, (1,))
        # Stride normalization has been removed, strides should be preserved
        self.assertEqual(z.stride(), (3,))

    @xfailIfTorchDynamo
    def test_from_dlpack_negative_strides(self):
        # torch.from_dlpack() on a NumPy array with negative strides used to
        # abort the process instead of raising a catchable Python exception.
        # See https://github.com/pytorch/pytorch/issues/188023.
        import numpy as np

        # 1-D negative stride
        a1 = np.arange(8.0)[::-1]
        with self.assertRaisesRegex(
            RuntimeError, "Storage size calculation overflowed"
        ):
            torch.from_dlpack(a1)

        # 2-D, one negative axis
        a2 = np.arange(12.0).reshape(3, 4)[:, ::-1]
        with self.assertRaisesRegex(
            RuntimeError, "Storage size calculation overflowed"
        ):
            torch.from_dlpack(a2)

    def test_dlpack_copy_fallback(self):
        """Test that copy parameter works even with producers that don't support it"""
        import numpy as np

        # Test copy=True - should work even if NumPy doesn't support copy parameter
        np_array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        t = from_dlpack(np_array, copy=True)

        # Verify it's a copy by modifying tensor and checking NumPy unchanged
        t[0] = 999.0
        self.assertEqual(np_array[0], 1.0)

        # Test copy=None (default) - should be zero-copy view
        np_array2 = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        t2 = from_dlpack(np_array2)
        t2[0] = 999.0
        self.assertEqual(np_array2[0], 999.0)

    def test_dlpack_unsupported_dtype_error(self):
        inp = torch.quantize_per_tensor(torch.randn(()), 0.1, 10, torch.qint8)

        with self.assertRaisesRegex(
            BufferError, ".* types are not supported by dlpack"
        ):
            from_dlpack(inp)

    @parametrize(
        "dtype",
        # Note: NumPy DLPack bool support only landed in 1.25.
        all_types_and_complex_and(torch.half, torch.uint16, torch.uint32, torch.uint64),
    )
    def test_numpy_dlpack_protocol_conversion(self, dtype):
        import numpy as np

        t = make_tensor((5,), dtype=dtype, device="cpu")

        if hasattr(np, "from_dlpack"):
            # DLPack support only available from NumPy 1.22 onwards.
            # Here, we test having another framework (NumPy) calling our
            # Tensor.__dlpack__ implementation.
            np_from_dlpack = np.from_dlpack(t)
            np_from_copy = t.numpy()
            self.assertEqual(np_from_dlpack, np_from_copy)

        # We can't use the array created above as input to from_dlpack.
        # That's because DLPack imported NumPy arrays are read-only.
        # Thus, we need to convert it to NumPy by using the numpy() method.
        t_arr = t.numpy()

        # Transform the NumPy array back using DLPack.
        res = from_dlpack(t_arr)

        self.assertEqual(t, res)
        self.assertEqual(t.data_ptr(), res.data_ptr())


class TestTorchDlPackDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    exact_dtype = True

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(
        *all_types_and_complex_and(
            torch.half,
            torch.bfloat16,
            torch.bool,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))
    def test_dlpack_capsule_conversion(self, device, dtype):
        x = make_tensor((5,), dtype=dtype, device=device)
        z = from_dlpack(to_dlpack(x))
        self.assertEqual(z, x)

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(
        *all_types_and_complex_and(
            torch.half,
            torch.bfloat16,
            torch.bool,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))
    def test_dlpack_protocol_conversion(self, device, dtype):
        x = make_tensor((5,), dtype=dtype, device=device)
        z = from_dlpack(x)
        self.assertEqual(z, x)

    @skipMeta
    @onlyNativeDeviceTypes
    def test_dlpack_shared_storage(self, device):
        dtype = torch.bfloat16 if device.startswith("mps") else torch.float64
        x = make_tensor((5,), dtype=dtype, device=device)
        z = from_dlpack(to_dlpack(x))
        z[0] = z[0] + 20.0
        self.assertEqual(z, x)

    def _dlpack_conversion_with_streams(self, stream, x):
        # DLPack protocol helps establish a correct stream order
        # (hence data dependency) at the exchange boundary.
        # DLPack manages this synchronization for us, so we don't need to
        # explicitly wait until x is populated
        if IS_JETSON:
            # DLPack protocol that establishes correct stream order
            # does not behave as expected on Jetson
            stream.synchronize()
        stream = torch.Stream()
        with stream:
            z = from_dlpack(x)
        stream.synchronize()
        return z

    @onlyAccelerator
    @skipMPS
    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool))
    def test_dlpack_conversion_with_streams(self, device, dtype):
        # Create a stream where the tensor will reside
        stream = torch.Stream()
        with stream:
            # Do an operation in the actual stream
            x = make_tensor((5,), dtype=dtype, device=device) + 1
        z = self._dlpack_conversion_with_streams(stream, x)
        self.assertEqual(z, x)

    @onlyAccelerator
    @skipMPS
    @dtypes(
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
    )
    def test_dlpack_conversion_with_streams_narrow_precision(self, device, dtype):
        stream = torch.Stream()
        with stream:
            x = make_tensor((5,), dtype=torch.uint8, device=device) + 1
            x = x.view(dtype)
        z = self._dlpack_conversion_with_streams(stream, x)
        self.assertEqual(z.view(torch.uint8), x.view(torch.uint8))

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(
        *all_types_and_complex_and(
            torch.half,
            torch.bfloat16,
            torch.bool,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))
    def test_from_dlpack(self, device, dtype):
        x = make_tensor((5,), dtype=dtype, device=device)
        y = torch.from_dlpack(x)
        self.assertEqual(x, y)

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(
        *all_types_and_complex_and(
            torch.half,
            torch.bfloat16,
            torch.bool,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfMPS(
        *all_mps_types_and(
            torch.bool, torch.cfloat, torch.chalf, torch.uint16, torch.uint32
        )
    )
    def test_from_dlpack_noncontinguous(self, device, dtype):
        x = make_tensor((25,), dtype=dtype, device=device).reshape(5, 5)

        y1 = x[0]
        y1_dl = torch.from_dlpack(y1)
        self.assertEqual(y1, y1_dl)

        y2 = x[:, 0]
        y2_dl = torch.from_dlpack(y2)
        self.assertEqual(y2, y2_dl)

        y3 = x[1, :]
        y3_dl = torch.from_dlpack(y3)
        self.assertEqual(y3, y3_dl)

        y4 = x[1]
        y4_dl = torch.from_dlpack(y4)
        self.assertEqual(y4, y4_dl)

        y5 = x.t()
        y5_dl = torch.from_dlpack(y5)
        self.assertEqual(y5, y5_dl)

    @onlyAccelerator
    @skipMPS
    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool))
    def test_dlpack_conversion_with_diff_streams(self, device, dtype):
        stream_a = torch.Stream()
        stream_b = torch.Stream()
        # DLPack protocol helps establish a correct stream order
        # (hence data dependency) at the exchange boundary.
        # the `tensor.__dlpack__` method will insert a synchronization event
        # in the current stream to make sure that it was correctly populated.
        with stream_a:
            x = make_tensor((5,), dtype=dtype, device=device) + 1
            z = torch.from_dlpack(x.__dlpack__(stream=stream_b.native_handle))
            stream_a.synchronize()
        stream_b.synchronize()
        self.assertEqual(z, x)

    @onlyAccelerator
    @skipMPS
    @dtypes(
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
    )
    def test_dlpack_conversion_with_diff_streams_narrow_precision(self, device, dtype):
        stream_a = torch.Stream()
        stream_b = torch.Stream()
        with stream_a:
            x = make_tensor((5,), dtype=torch.uint8, device=device) + 1
            x = x.view(dtype)
            z = torch.from_dlpack(x.__dlpack__(stream=stream_b.native_handle))
            stream_a.synchronize()
        stream_b.synchronize()
        self.assertEqual(z.view(torch.uint8), x.view(torch.uint8))

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(
        *all_types_and_complex_and(
            torch.half,
            torch.bfloat16,
            torch.bool,
            torch.uint16,
            torch.uint32,
            torch.uint64,
        )
    )
    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))
    def test_from_dlpack_dtype(self, device, dtype):
        x = make_tensor((5,), dtype=dtype, device=device)
        y = torch.from_dlpack(x)
        if x.dtype != y.dtype:
            raise AssertionError(f"dtype mismatch: {x.dtype} != {y.dtype}")

    @skipMeta
    @onlyCUDA
    def test_dlpack_default_stream(self, device):
        class DLPackTensor:
            def __init__(self, tensor):
                self.tensor = tensor

            def __dlpack_device__(self):
                return self.tensor.__dlpack_device__()

            def __dlpack__(self, stream=None):
                if torch.version.hip is None:
                    if stream != 1:
                        raise AssertionError(f"expected stream=1, got {stream}")
                else:
                    if stream != 0:
                        raise AssertionError(f"expected stream=0, got {stream}")
                capsule = self.tensor.__dlpack__(stream=stream)
                return capsule

        # CUDA-based tests runs on non-default streams
        with torch.cuda.stream(torch.cuda.default_stream()):
            x = DLPackTensor(make_tensor((5,), dtype=torch.float32, device=device))
            from_dlpack(x)

    @skipMeta
    @onlyCUDA
    def test_dlpack_convert_default_stream(self, device):
        # tests run on non-default stream, so _sleep call
        # below will run on a non-default stream, causing
        # default stream to wait due to inserted syncs
        torch.cuda.default_stream().synchronize()
        # run _sleep call on a non-default stream, causing
        # default stream to wait due to inserted syncs
        side_stream = torch.cuda.Stream()
        with torch.cuda.stream(side_stream):
            x = torch.zeros(1, device=device)
            torch.cuda._sleep(2**20)
            self.assertTrue(torch.cuda.default_stream().query())
            # ROCm uses stream 0 for default stream, CUDA uses stream 1
            default_stream_id = 0 if torch.version.hip else 1
            x.__dlpack__(stream=default_stream_id)
        # check that the default stream has work (a pending cudaStreamWaitEvent)
        self.assertFalse(torch.cuda.default_stream().query())

    @skipMeta
    @onlyOn(["cuda", "xpu"])
    def test_from_dlpack_passes_current_stream(self, device):
        class DLPackTensor:
            def __init__(self, tensor):
                self.tensor = tensor
                self.streams = []

            def __dlpack_device__(self):
                return self.tensor.__dlpack_device__()

            def __dlpack__(self, **kwargs):
                self.streams.append(kwargs.get("stream", "missing"))
                return self.tensor.__dlpack__(**kwargs)

        x = make_tensor((5,), dtype=torch.float32, device=device)
        producer = DLPackTensor(x)
        side_stream = torch.Stream(device)
        with side_stream:
            y = from_dlpack(producer)
        self.assertEqual(producer.streams, [side_stream.native_handle])
        self.assertEqual(y, x)

    @onlyXPU
    @parametrize("rejected", ["stream", "max_version", "both"])
    def test_from_dlpack_drops_rejected_stream(self, device, rejected):
        class DLPackTensor:
            def __init__(self, tensor):
                self.tensor = tensor
                self.calls = []

            def __dlpack_device__(self):
                return self.tensor.__dlpack_device__()

            def __dlpack__(self, **kwargs):
                self.calls.append(dict(kwargs))
                no_stream = rejected in ("stream", "both")
                no_version = rejected in ("max_version", "both")
                if (no_stream and kwargs.get("stream") is not None) or (
                    no_version and "max_version" in kwargs
                ):
                    raise TypeError("rejected keyword")
                return self.tensor.__dlpack__(**kwargs)

        x = make_tensor((5,), dtype=torch.float32, device=device)
        producer = DLPackTensor(x)
        self.assertEqual(from_dlpack(producer, copy=False), x)
        self.assertIn("stream", producer.calls[0])
        last = producer.calls[-1]
        self.assertEqual("stream" in last, rejected == "max_version")
        self.assertEqual("max_version" in last, rejected == "stream")
        self.assertIs(last.get("copy"), False)
        if rejected == "stream":
            self.assertEqual(len(producer.calls), 2)

    # MPS does not support Stream.native_handle.
    @onlyOn(["cuda", "xpu", "mps"])
    @expectedFailureMPS
    @parametrize("copy", [None, True], name_fn=lambda c: "copy" if c else "no_copy")
    def test_dlpack_stream_handshake(self, device, copy):
        # 256 MiB, so the producer is still copying it when the streams are queried
        x = torch.ones(2**26, device=device)
        consumer, producer = torch.Stream(device), torch.Stream(device)
        # A fresh XPU pool queue is slow on first use, which can outlast the copy.
        consumer.wait_stream(producer)
        torch.accelerator.synchronize()
        with producer:
            # With copy=True the producer starts idle, so only the export's own clone
            # keeps it busy and a wait enqueued before that clone would not block.
            y = x if copy else x.clone()
            capsule = y.__dlpack__(stream=consumer.native_handle, copy=copy)
            # Query the consumer first: if it waits on the producer, it cannot become
            # idle before the producer does, so the second query cannot false-fail.
            consumer_idle = consumer.query()
            producer_busy = not producer.query()
        torch.accelerator.synchronize()
        if not producer_busy:
            self.skipTest("inconclusive: the producer finished before the queries")
        self.assertFalse(consumer_idle)
        self.assertEqual(torch.from_dlpack(capsule), x)

    @skipMeta
    @onlyNativeDeviceTypes
    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16))
    def test_dlpack_tensor_invalid_stream(self, device, dtype):
        with self.assertRaises(TypeError):
            x = make_tensor((5,), dtype=dtype, device=device)
            x.__dlpack__(stream=object())

    @skipMeta
    @onlyCUDA
    def test_dlpack_cuda_per_thread_stream(self, device):
        # Test whether we raise an error if we are trying to use per-thread default
        # stream, which is currently not supported by PyTorch.
        x = make_tensor((5,), dtype=torch.float32, device=device)

        if TEST_WITH_ROCM:
            context = self.assertRaisesRegex(
                AssertionError, r"unsupported stream on ROCm: 2"
            )
        else:
            context = self.assertRaisesRegex(
                BufferError, "per-thread default stream is not supported"
            )

        with context:
            x.__dlpack__(stream=2)

    @skipMeta
    @onlyCUDA
    @skipCUDAIfNotRocm
    def test_dlpack_invalid_rocm_streams(self, device):
        # Test that we correctly raise errors on unsupported ROCm streams.
        def test(x, stream):
            with self.assertRaisesRegex(
                AssertionError, r"unsupported stream on ROCm: \d"
            ):
                x.__dlpack__(stream=stream)

        x = make_tensor((5,), dtype=torch.float32, device=device)
        test(x, stream=1)
        test(x, stream=2)

    @skipMeta
    @onlyCUDA
    def test_dlpack_invalid_cuda_streams(self, device):
        x = make_tensor((5,), dtype=torch.float32, device=device)

        if TEST_WITH_ROCM:
            # On ROCm, stream=0 is valid (default stream).
            self.assertIsNotNone(x.__dlpack__(stream=0))
        else:
            # CUDA raises AssertionError for stream=0
            with self.assertRaisesRegex(
                AssertionError, r"unsupported stream on CUDA: \d"
            ):
                x.__dlpack__(stream=0)

    @onlyXPU
    @parametrize("max_version", [None, (1, 0)])
    def test_dlpack_xpu_streams(self, device, max_version):
        x = make_tensor((5,), dtype=torch.float32, device=device)
        current = torch.xpu.current_stream(device)
        other = torch.xpu.Stream(device)
        for stream, copy in (
            (None, None),
            (-1, None),
            (current.sycl_queue, None),
            (other.sycl_queue, None),
            (other.sycl_queue, True),
        ):
            capsule = x.__dlpack__(stream=stream, max_version=max_version, copy=copy)
            self.assertEqual(torch.from_dlpack(capsule), x)
        for stream in (0, 1, 2):
            with self.assertRaisesRegex(BufferError, f"stream on XPU: {stream}"):
                x.__dlpack__(stream=stream, max_version=max_version)

    @skipMeta
    @onlyCUDA
    @deviceCountAtLeast(2)
    def test_dlpack_tensor_on_different_device(self, devices):
        dev0, dev1 = devices[:2]

        with torch.device(dev0):
            x = make_tensor((5,), dtype=torch.float32, device=dev0)

        with self.assertRaisesRegex(
            BufferError, r"Can't export tensors on a different CUDA device"
        ):
            with torch.accelerator.device_index(torch.device(dev1).index):
                x.__dlpack__()

    @skipMeta
    @onlyNativeDeviceTypes
    def test_automatically_select_in_creation(self, device):
        # Create a new tensor, and wrap it using TensorDLPackWrapper.
        tensor = torch.rand(10, device=device)
        wrap = TensorDLPackWrapper(tensor)
        # Create a new tensor from the wrapper.
        # This should identify that the wrapper class provides the DLPack methods
        # and use them for creating the new tensor, instead of iterating element
        # by element.
        new_tensor = torch.tensor(wrap)
        self.assertEqual(tensor, new_tensor)

    @skipMeta
    @skipIfTorchDynamo("__dlpack__ doesn't work with dynamo")
    @onlyNativeDeviceTypes
    def test_max_version(self, device):
        def capsule_name(kwargs):
            is_versioned = "max_version" in kwargs and kwargs["max_version"][0] >= 1
            return "dltensor_versioned" if is_versioned else "dltensor"

        def test(device, **kwargs):
            inp = make_tensor((5,), dtype=torch.float32, device=device)

            # Make sure we are actually using the (un)versioned DLPack tensor, based on the
            # informed keyword arguments.
            capsule = inp.__dlpack__(**kwargs)
            self.assertRegex(
                str(capsule), f"""capsule object "{capsule_name(kwargs)}" at"""
            )

            out = torch.from_dlpack(capsule)
            self.assertEqual(inp, out)

        # Use the DLPack 0.X version implementation, since max_version=None.
        test(device)
        # Use the DLPack 0.X version implementation.
        test(device, max_version=(0, 8))
        # Current highest DLPack version implemented.
        test(device, max_version=(1, 0))
        # Newer DLPack version.
        # Consumer should still be able to process a smaller version capsule.
        test(device, max_version=(2, 0))

    def _test_from_dlpack(self, device, out_device=None, copy=None):
        if isinstance(device, str):
            device = torch.device(device)

        inp = make_tensor((5,), dtype=torch.float32, device=device)
        out = torch.from_dlpack(inp, device=out_device, copy=copy)

        if out_device is None:
            out_device = device
        if isinstance(out_device, str):
            out_device = torch.device(out_device)

        self.assertEqual(inp, out)
        self.assertEqual(out.device, out_device)

        # They should be moved (i.e. not copied) only if:
        #   (a) we are forcing move, i.e. copy=False
        #   (b) the output device is the same as the input one AND copy is None
        if copy is False or (copy is None and device == out_device):
            self.assertEqual(inp.data_ptr(), out.data_ptr())
        else:
            # Otherwise, inp should be copied.
            self.assertNotEqual(inp.data_ptr(), out.data_ptr())

    @onlyAccelerator
    def test_copy(self, device):
        # Force-copy same device tensor.
        self._test_from_dlpack(device, copy=True)
        self._test_from_dlpack(device, out_device=device, copy=True)
        # Output should be in a different device, i.e. should have been copied.
        self._test_from_dlpack(device, out_device="cpu")
        self._test_from_dlpack(device, out_device="cpu", copy=True)

    @onlyAccelerator
    def test_no_copy(self, device):
        # No copy, since tensor lives in the same device.
        self._test_from_dlpack(device)
        self._test_from_dlpack(device, copy=False)
        self._test_from_dlpack(device, out_device=device)
        self._test_from_dlpack(device, out_device=device, copy=False)

    @onlyAccelerator
    def test_needs_copy_error(self, device):
        with self.assertRaisesRegex(ValueError, r"cannot move .* tensor from .*"):
            self._test_from_dlpack(device, out_device="cpu", copy=False)

    @skipMeta
    @onlyNativeDeviceTypes
    def test_unsupported_device_error(self, device):
        inp = make_tensor((5,), dtype=torch.float32, device=device)
        dl_device_type = DLDeviceType.kDLHexagon

        with self.assertRaisesRegex(
            BufferError, f"Unsupported device_type: {int(dl_device_type)}"
        ):
            inp.__dlpack__(max_version=(1, 0), dl_device=(dl_device_type, 0))

    @xfailCUDAIfSM89OrLaterOnWindows
    @skipMeta
    @onlyNativeDeviceTypes
    def test_dlpack_exchange_api(self, device):
        """Comprehensive test of all DLPack Exchange API functions using inline C++"""
        # Check that the C API capsule exists and get it
        self.assertTrue(hasattr(torch.Tensor, "__dlpack_c_exchange_api__"))
        api_capsule = torch.Tensor.__dlpack_c_exchange_api__
        self.assertEqual(
            type(api_capsule).__name__, "PyCapsule", "API should be a PyCapsule"
        )
        self.assertRegex(str(api_capsule), r'capsule object "dlpack_exchange_api"')
        tensor = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 4)

        source = """
        #include <torch/extension.h>
        #include <ATen/dlpack.h>
        #include <pybind11/pybind11.h>
        #include <memory>

        namespace py = pybind11;

        void test_dlpack_exchange_api(at::Tensor tensor, py::object api_obj, bool test_stream_exchange) {
            PyObject* api_capsule = api_obj.ptr();
            TORCH_CHECK(PyCapsule_IsValid(api_capsule, "dlpack_exchange_api"),
                        "Invalid or mismatched DLPack exchange API capsule");
            const DLPackExchangeAPI* api =
                static_cast<const DLPackExchangeAPI*>(
                    PyCapsule_GetPointer(api_capsule, "dlpack_exchange_api"));

            // Test 1: API structure and version
            {
                TORCH_CHECK(api != nullptr, "API pointer is NULL");
                TORCH_CHECK(api->header.version.major == DLPACK_MAJOR_VERSION,
                            "Expected major version ", DLPACK_MAJOR_VERSION,
                            ", got ", api->header.version.major);
                TORCH_CHECK(api->header.version.minor == DLPACK_MINOR_VERSION,
                            "Expected minor version ", DLPACK_MINOR_VERSION,
                            ", got ", api->header.version.minor);
                TORCH_CHECK(api->managed_tensor_allocator != nullptr,
                            "managed_tensor_allocator is NULL");
                TORCH_CHECK(api->managed_tensor_from_py_object_no_sync != nullptr,
                            "managed_tensor_from_py_object_no_sync is NULL");
                TORCH_CHECK(api->managed_tensor_to_py_object_no_sync != nullptr,
                            "managed_tensor_to_py_object_no_sync is NULL");
                TORCH_CHECK(api->dltensor_from_py_object_no_sync != nullptr,
                            "dltensor_from_py_object_no_sync is NULL");
                TORCH_CHECK(api->current_work_stream != nullptr,
                            "current_work_stream is NULL");
            }

            // Test 2: managed_tensor_allocator
            {
                DLTensor prototype;
                prototype.device.device_type = kDLCPU;
                prototype.device.device_id = 0;
                prototype.ndim = 3;
                int64_t shape[3] = {3, 4, 5};
                prototype.shape = shape;
                prototype.strides = nullptr;
                DLDataType dtype;
                dtype.code = kDLFloat;
                dtype.bits = 32;
                dtype.lanes = 1;
                prototype.dtype = dtype;
                prototype.data = nullptr;
                prototype.byte_offset = 0;

                DLManagedTensorVersioned* out_tensor = nullptr;
                int result = api->managed_tensor_allocator(
                    &prototype, &out_tensor, nullptr, nullptr);
                TORCH_CHECK(result == 0, "Allocator failed with code ", result);
                TORCH_CHECK(out_tensor != nullptr, "Allocator returned NULL");
                TORCH_CHECK(out_tensor->dl_tensor.ndim == 3,
                            "Expected ndim 3, got ", out_tensor->dl_tensor.ndim);
                TORCH_CHECK(out_tensor->dl_tensor.shape[0] == 3,
                            "Expected shape[0] = 3, got ", out_tensor->dl_tensor.shape[0]);
                TORCH_CHECK(out_tensor->dl_tensor.shape[1] == 4,
                            "Expected shape[1] = 4, got ", out_tensor->dl_tensor.shape[1]);
                TORCH_CHECK(out_tensor->dl_tensor.shape[2] == 5,
                            "Expected shape[2] = 5, got ", out_tensor->dl_tensor.shape[2]);
                TORCH_CHECK(out_tensor->dl_tensor.dtype.code == kDLFloat,
                            "Expected dtype code kDLFloat, got ",
                            out_tensor->dl_tensor.dtype.code);
                TORCH_CHECK(out_tensor->dl_tensor.dtype.bits == 32,
                            "Expected dtype bits 32, got ", out_tensor->dl_tensor.dtype.bits);
                TORCH_CHECK(out_tensor->dl_tensor.device.device_type == kDLCPU,
                            "Expected device type kDLCPU, got ",
                            out_tensor->dl_tensor.device.device_type);
                if (out_tensor->deleter) {
                    out_tensor->deleter(out_tensor);
                }
            }

            // Test 3: managed_tensor_from_py_object_no_sync
            {
                std::unique_ptr<PyObject, decltype(&Py_DecRef)> py_obj(
                    THPVariable_Wrap(tensor), &Py_DecRef);
                TORCH_CHECK(py_obj.get() != nullptr, "Failed to wrap tensor to PyObject");

                DLManagedTensorVersioned* out_tensor = nullptr;
                int result = api->managed_tensor_from_py_object_no_sync(
                    py_obj.get(), &out_tensor);

                TORCH_CHECK(result == 0,
                            "from_py_object_no_sync failed with code ", result);
                TORCH_CHECK(out_tensor != nullptr,
                            "from_py_object_no_sync returned NULL");
                TORCH_CHECK(out_tensor->version.major == DLPACK_MAJOR_VERSION,
                            "Expected major version ", DLPACK_MAJOR_VERSION,
                            ", got ", out_tensor->version.major);
                TORCH_CHECK(out_tensor->version.minor == DLPACK_MINOR_VERSION,
                            "Expected minor version ", DLPACK_MINOR_VERSION,
                            ", got ", out_tensor->version.minor);
                TORCH_CHECK(out_tensor->dl_tensor.ndim == 3,
                            "Expected ndim 3, got ", out_tensor->dl_tensor.ndim);
                TORCH_CHECK(out_tensor->dl_tensor.shape[0] == 2,
                            "Expected shape[0] = 2, got ", out_tensor->dl_tensor.shape[0]);
                TORCH_CHECK(out_tensor->dl_tensor.shape[1] == 3,
                            "Expected shape[1] = 3, got ", out_tensor->dl_tensor.shape[1]);
                TORCH_CHECK(out_tensor->dl_tensor.shape[2] == 4,
                            "Expected shape[2] = 4, got ", out_tensor->dl_tensor.shape[2]);
                TORCH_CHECK(out_tensor->dl_tensor.dtype.code == kDLFloat,
                            "Expected dtype code kDLFloat, got ",
                            out_tensor->dl_tensor.dtype.code);
                TORCH_CHECK(out_tensor->dl_tensor.dtype.bits == 32,
                            "Expected dtype bits 32, got ",
                            out_tensor->dl_tensor.dtype.bits);
                TORCH_CHECK(out_tensor->dl_tensor.data != nullptr,
                            "Data pointer is NULL");

                if (out_tensor->deleter) {
                    out_tensor->deleter(out_tensor);
                }
            }

            // Test 4: managed_tensor_to_py_object_no_sync
            {
                std::unique_ptr<PyObject, decltype(&Py_DecRef)> py_obj(
                    THPVariable_Wrap(tensor), &Py_DecRef);
                TORCH_CHECK(py_obj.get() != nullptr, "Failed to wrap tensor to PyObject");

                DLManagedTensorVersioned* managed_tensor = nullptr;
                int result = api->managed_tensor_from_py_object_no_sync(
                    py_obj.get(), &managed_tensor);
                TORCH_CHECK(result == 0, "from_py_object_no_sync failed");
                TORCH_CHECK(managed_tensor != nullptr,
                            "from_py_object_no_sync returned NULL");

                std::unique_ptr<PyObject, decltype(&Py_DecRef)> py_obj_out(
                    nullptr, &Py_DecRef);
                PyObject* py_obj_out_raw = nullptr;
                result = api->managed_tensor_to_py_object_no_sync(
                    managed_tensor, reinterpret_cast<void**>(&py_obj_out_raw));
                py_obj_out.reset(py_obj_out_raw);

                TORCH_CHECK(result == 0,
                            "to_py_object_no_sync failed with code ", result);
                TORCH_CHECK(py_obj_out.get() != nullptr,
                            "to_py_object_no_sync returned NULL");
                TORCH_CHECK(THPVariable_Check(py_obj_out.get()),
                            "Returned PyObject is not a Tensor");

                at::Tensor result_tensor = THPVariable_Unpack(py_obj_out.get());
                TORCH_CHECK(result_tensor.dim() == 3,
                            "Expected 3 dimensions, got ", result_tensor.dim());
                TORCH_CHECK(result_tensor.size(0) == 2,
                            "Expected size(0) = 2, got ", result_tensor.size(0));
                TORCH_CHECK(result_tensor.size(1) == 3,
                            "Expected size(1) = 3, got ", result_tensor.size(1));
                TORCH_CHECK(result_tensor.size(2) == 4,
                            "Expected size(2) = 4, got ", result_tensor.size(2));
                TORCH_CHECK(result_tensor.scalar_type() == at::kFloat,
                            "Expected dtype kFloat, got ", result_tensor.scalar_type());
            }

            // Test 5: dltensor_from_py_object_no_sync (non-owning conversion)
            DLDeviceType device_type;
            int32_t device_id;
            {
                std::unique_ptr<PyObject, decltype(&Py_DecRef)> py_obj(
                    THPVariable_Wrap(tensor), &Py_DecRef);
                TORCH_CHECK(py_obj.get() != nullptr, "Failed to wrap tensor to PyObject");

                DLTensor dltensor;
                int result = api->dltensor_from_py_object_no_sync(py_obj.get(), &dltensor);
                TORCH_CHECK(result == 0,
                            "dltensor_from_py_object_no_sync failed with code ", result);
                TORCH_CHECK(dltensor.ndim == 3, "Expected ndim 3, got ", dltensor.ndim);
                TORCH_CHECK(dltensor.shape[0] == 2,
                            "Expected shape[0] = 2, got ", dltensor.shape[0]);
                TORCH_CHECK(dltensor.shape[1] == 3,
                            "Expected shape[1] = 3, got ", dltensor.shape[1]);
                TORCH_CHECK(dltensor.shape[2] == 4,
                            "Expected shape[2] = 4, got ", dltensor.shape[2]);
                TORCH_CHECK(dltensor.dtype.code == kDLFloat,
                            "Expected dtype code kDLFloat, got ", dltensor.dtype.code);
                TORCH_CHECK(dltensor.dtype.bits == 32,
                            "Expected dtype bits 32, got ", dltensor.dtype.bits);
                TORCH_CHECK(dltensor.data != nullptr, "Data pointer is NULL");

                // Capture device info for stream test
                device_type = dltensor.device.device_type;
                device_id = dltensor.device.device_id;
            }

            // Test 6: current_work_stream
            {
                if (test_stream_exchange) {
                    void* stream_out = nullptr;
                    int result = api->current_work_stream(device_type, device_id, &stream_out);
                    TORCH_CHECK(result == 0,
                                "current_work_stream failed with code ", result);
                    TORCH_CHECK(stream_out != nullptr,
                                "Expected stream to be non-NULL");
                }
            }
        }
        """

        # Load and compile the inline C++ test
        from torch.utils import cpp_extension

        # No with_sycl: the source has no device code, g++ is enough.
        module = cpp_extension.load_inline(
            name="test_dlpack_exchange_api",
            cpp_sources=[source],
            functions=["test_dlpack_exchange_api"],
            verbose=False,
            with_cuda=device.startswith("cuda"),
        )

        # Run the comprehensive C++ test
        module.test_dlpack_exchange_api(
            tensor, api_capsule, device.startswith(("cuda", "xpu"))
        )

    @skipMeta
    @onlyNativeDeviceTypes
    def test_dlpack_exchange_api_sliced(self, device):
        # Regression: on MPS, DLTensor.data is an opaque id<MTLBuffer>, so
        # toDLPackNonOwning must export the storage base and carry the view
        # offset in byte_offset rather than doing pointer arithmetic on the
        # handle. Every other backend keeps exporting data_ptr() with
        # byte_offset == 0, which consumers such as CuteDSL rely on.
        api_capsule = torch.Tensor.__dlpack_c_exchange_api__
        base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 6)
        sliced = base[1:3, :]  # storage_offset = 6, elemsize = 4 -> byte_offset = 24

        source = """
        #include <torch/extension.h>
        #include <ATen/dlpack.h>
        #include <pybind11/pybind11.h>
        #include <memory>

        namespace py = pybind11;

        void check_sliced_dltensor(
            at::Tensor base, at::Tensor sliced, py::object api_obj) {
            const DLPackExchangeAPI* api =
                static_cast<const DLPackExchangeAPI*>(
                    PyCapsule_GetPointer(api_obj.ptr(), "dlpack_exchange_api"));
            TORCH_CHECK(api != nullptr, "API pointer is NULL");

            std::unique_ptr<PyObject, decltype(&Py_DecRef)> py_obj(
                THPVariable_Wrap(sliced), &Py_DecRef);
            TORCH_CHECK(py_obj.get() != nullptr, "Failed to wrap tensor");

            DLTensor dltensor;
            int result = api->dltensor_from_py_object_no_sync(py_obj.get(), &dltensor);
            TORCH_CHECK(result == 0,
                        "dltensor_from_py_object_no_sync failed with code ", result);

            // base covers the whole storage, so its data_ptr() is the storage
            // base (on MPS, the unmodified id<MTLBuffer>).
            void* expected_data;
            uint64_t expected_offset;
            if (sliced.device().type() == at::kMPS) {
                expected_data = base.mutable_data_ptr();
                expected_offset =
                    sliced.storage_offset() * c10::elementSize(sliced.scalar_type());
            } else {
                expected_data = sliced.mutable_data_ptr();
                expected_offset = 0;
            }

            TORCH_CHECK(dltensor.data == expected_data,
                        "unexpected DLTensor.data for a sliced tensor");
            TORCH_CHECK(dltensor.byte_offset == expected_offset,
                        "byte_offset should be ", expected_offset,
                        ", got ", dltensor.byte_offset);
        }
        """

        from torch.utils import cpp_extension

        module = cpp_extension.load_inline(
            name="test_sliced_dltensor",
            cpp_sources=[source],
            functions=["check_sliced_dltensor"],
            verbose=False,
            with_cuda=device.startswith("cuda"),
        )
        module.check_sliced_dltensor(base, sliced, api_capsule)

    @onlyAccelerator
    def test_numpy_cross_device_transfer(self, device):
        """Test cross-device transfer from NumPy (CPU) to PyTorch on an accelerator.

        This tests the fix for issue #169186 where torch.from_dlpack(numpy_array, device="cuda")
        would fail with "unsupported device requested" because PyTorch incorrectly asked
        NumPy to create a CUDA DLPack capsule instead of handling the device transfer itself.

        According to the DLPack spec, the consumer (PyTorch) is responsible for constructing
        the final array on the target device, not the producer (NumPy).
        """
        import numpy as np

        device_type = torch.device(device).type
        np_array = np.arange(10, dtype=np.float32)
        expected = torch.arange(10, dtype=torch.float32, device=device)

        # Test 1: copy=None (default) - should allow copy for cross-device
        t1 = from_dlpack(np_array, device=device)
        self.assertEqual(t1.device.type, device_type)
        self.assertEqual(t1, expected)

        # Test 2: copy=True - explicit copy
        t2 = from_dlpack(np_array, device=device, copy=True)
        self.assertEqual(t2.device.type, device_type)
        self.assertEqual(t2, expected)

        # Test 3: copy=False - should raise ValueError (can't do cross-device without copy)
        with self.assertRaisesRegex(
            ValueError, r"cannot move .* tensor from .* to .* without copying"
        ):
            from_dlpack(np_array, device=device, copy=False)

        # Test 4: device as string vs torch.device object (both should work)
        t_str = from_dlpack(np_array, device=device_type)
        t_obj = from_dlpack(np_array, device=torch.device(device_type))
        self.assertEqual(t_str.device.type, device_type)
        self.assertEqual(t_obj.device.type, device_type)
        self.assertEqual(t_str, t_obj)

        # Test 5: Regression - CPU -> CPU should still be zero-copy (share memory)
        np_array2 = np.arange(5, dtype=np.float32)
        t_cpu = from_dlpack(np_array2, device="cpu", copy=None)
        self.assertEqual(t_cpu.device.type, "cpu")
        # Should share memory
        self.assertEqual(t_cpu.data_ptr(), torch.from_numpy(np_array2).data_ptr())
        # Mutation should affect both
        t_cpu[0] = 999
        self.assertEqual(np_array2[0], 999)

    @onlyAccelerator
    @deviceCountAtLeast(2)
    def test_numpy_cross_device_multi_gpu(self, devices):
        """Test cross-device transfer to specific accelerator devices by index."""
        import numpy as np

        dev0, dev1 = devices[:2]
        np_array = np.arange(5, dtype=np.float32)

        # Test transfer to the first device
        t0 = from_dlpack(np_array, device=dev0)
        self.assertEqual(t0.device, torch.device(dev0))
        expected = torch.arange(5, dtype=torch.float32, device=dev0)
        self.assertEqual(t0, expected)

        # Test transfer to the second device
        t1 = from_dlpack(np_array, device=dev1)
        self.assertEqual(t1.device, torch.device(dev1))
        expected = torch.arange(5, dtype=torch.float32, device=dev1)
        self.assertEqual(t1, expected)

        # Verify they're on different devices
        self.assertNotEqual(t0.device, t1.device)

    @onlyAccelerator
    @skipCUDAIf(not SM80OrLater, "SM80+ required")
    @skipIfTorchDynamo(
        "ReadOnlyTensorWrapper is eager-only; __dlpack__ unsupported in dynamo"
    )
    def test_readonly_wrapper_bare_capsule_is_valid(self, device):
        a = torch.randn(8, device=device, dtype=torch.float32)
        a_cow = a._lazy_clone()
        self.assertTrue(torch._C._is_cow_tensor(a_cow))
        addr = a_cow.const_data_ptr()

        # Bare-capsule protocol: from_dlpack() calls __dlpack__() directly and
        # ignores __dlpack_c_exchange_api__ (the fast path covered by
        # TestReadOnlyDLPack.test_wrapper_routes_fast_path_to_const_api).
        back = torch.from_dlpack(ReadOnlyTensorWrapper(a_cow))

        self.assertTrue(torch._C._is_cow_tensor(a_cow))
        self.assertEqual(a_cow.const_data_ptr(), addr)
        torch.testing.assert_close(back, a)


instantiate_parametrized_tests(TestTorchDlPack)
instantiate_device_type_tests(
    TestTorchDlPackDevice, globals(), allow_mps=True, allow_xpu=True
)


# ReadOnlyTensorWrapper is an eager, runtime-only export shim that rejects all
# ops except the DLPack protocol; Dynamo tracing probes it (e.g. descriptor
# __get__) and trips that rejection, and __dlpack__ does not work under Dynamo
# anyway (see skips above). These tests are eager-only.
@skipIfTorchDynamo(
    "ReadOnlyTensorWrapper is eager-only; __dlpack__ unsupported in dynamo"
)
class TestReadOnlyDLPack(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # These tests exercise the read-only DLPack export path and the
    # ReadOnlyTensorWrapper subclass. The behavior (const_data_ptr export, the
    # READ_ONLY flag, copy-on-write preservation, op rejection) is device
    # independent, so they run on CPU.

    def test_read_only_export_does_not_materialize_cow(self):
        # Exporting a copy-on-write tensor read-only must not materialize it,
        # because the export goes through const_data_ptr().
        base = torch.arange(8, dtype=torch.float32)
        clone = base._lazy_clone()
        self.assertTrue(torch._C._is_cow_tensor(base))
        self.assertTrue(torch._C._is_cow_tensor(clone))

        # const_data_ptr() is the pointer the read-only export actually hands
        # out (storage base + view offset) and does not materialize COW, so it
        # is the right thing to compare against. _data_address would only match
        # when storage_offset() == 0.
        data_before = clone.const_data_ptr()
        clone.__dlpack__(max_version=(1, 0), read_only=True)

        # Still copy-on-write, same data pointer, source untouched too.
        self.assertTrue(torch._C._is_cow_tensor(clone))
        self.assertTrue(torch._C._is_cow_tensor(base))
        self.assertEqual(clone.const_data_ptr(), data_before)

    def test_writable_export_materializes_cow(self):
        # Control: the default (writable) export goes through data_ptr(), which
        # materializes a copy-on-write tensor. This guards against the read-only
        # test passing for the wrong reason.
        base = torch.arange(8, dtype=torch.float32)
        clone = base._lazy_clone()
        self.assertTrue(torch._C._is_cow_tensor(clone))

        clone.__dlpack__(max_version=(1, 0))
        self.assertFalse(torch._C._is_cow_tensor(clone))

    def test_read_only_requires_versioned(self):
        # read_only cannot be represented on the legacy (unversioned) struct.
        x = torch.arange(4, dtype=torch.float32)
        with self.assertRaisesRegex(BufferError, "versioned DLPack"):
            x.__dlpack__(read_only=True)
        with self.assertRaisesRegex(BufferError, "versioned DLPack"):
            x.__dlpack__(max_version=(0, 8), read_only=True)

    def test_wrapper_shares_storage(self):
        x = torch.arange(8, dtype=torch.float32)
        ro = ReadOnlyTensorWrapper(x)
        self.assertIsInstance(ro, torch.Tensor)
        # Use a disabled-subclass guard to read the address without tripping the
        # op-rejection logic.
        with torch._C.DisableTorchFunctionSubclass():
            self.assertEqual(ro.data_ptr(), x.data_ptr())

    def test_wrapper_routes_fast_path_to_const_api(self):
        # tvm-ffi / CuteDSL read __dlpack_c_exchange_api__ off the type. The
        # wrapper must expose the const (read-only) exchange API, not the
        # default writable one.
        def _ptr(capsule):
            import ctypes

            get = ctypes.pythonapi.PyCapsule_GetPointer
            get.restype = ctypes.c_void_p
            get.argtypes = [ctypes.py_object, ctypes.c_char_p]
            return get(capsule, b"dlpack_exchange_api")

        wrapper_api = _ptr(ReadOnlyTensorWrapper.__dlpack_c_exchange_api__)
        const_api = _ptr(torch._C._const_dlpack_exchange_api())
        default_api = _ptr(torch._C._dlpack_exchange_api())
        tensor_api = _ptr(torch.Tensor.__dlpack_c_exchange_api__)

        self.assertEqual(wrapper_api, const_api)
        self.assertNotEqual(wrapper_api, default_api)
        self.assertEqual(tensor_api, default_api)

    def test_wrapper_allows_dlpack_methods(self):
        x = torch.arange(8, dtype=torch.float32)
        ro = ReadOnlyTensorWrapper(x)
        # __dlpack_device__ and __dlpack__ must work; round-trip must be exact.
        self.assertEqual(ro.__dlpack_device__(), x.__dlpack_device__())
        back = from_dlpack(ro)
        self.assertEqual(back, x)
        with torch._C.DisableTorchFunctionSubclass():
            self.assertEqual(back.data_ptr(), x.data_ptr())

    def test_wrapper_forbids_other_operations(self):
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        ro = ReadOnlyTensorWrapper(x)
        ops = [
            lambda: ro + 1,
            lambda: ro * 2,
            lambda: ro @ ro.T,
            lambda: ro.sum(),
            lambda: ro.clone(),
            lambda: ro.reshape(8),
            lambda: ro.mul_(2),
            lambda: ro.data_ptr(),
            lambda: ro.to(torch.float64),
            lambda: torch.add(ro, ro),
        ]
        for op in ops:
            with self.assertRaisesRegex(RuntimeError, "only supports DLPack export"):
                op()

    def _require_numpy_versioned_dlpack(self):
        # Read-only export requires the versioned (DLPack 1.0) protocol. NumPy
        # only consumes versioned capsules from 2.1 onwards; older NumPy has
        # from_dlpack but errors on a versioned capsule ("PyCapsule_GetPointer
        # called with incorrect name"). Return the numpy module or skip.
        np = __import__("numpy")
        version = tuple(int(p) for p in np.__version__.split(".")[:2])
        if version < (2, 1):
            self.skipTest("numpy too old to consume versioned DLPack capsules")
        return np

    def test_wrapper_numpy_export_is_read_only(self):
        # NumPy honors DLPACK_FLAG_BITMASK_READ_ONLY: a wrapped tensor exported
        # to NumPy must be non-writeable, while a plain tensor is writeable.
        np = self._require_numpy_versioned_dlpack()
        x = torch.arange(8, dtype=torch.float32)
        self.assertTrue(np.from_dlpack(x).flags.writeable)
        self.assertFalse(np.from_dlpack(ReadOnlyTensorWrapper(x)).flags.writeable)

    def test_wrapper_numpy_export_does_not_materialize_cow(self):
        np = self._require_numpy_versioned_dlpack()
        base = torch.arange(8, dtype=torch.float32)
        clone = base._lazy_clone()
        self.assertTrue(torch._C._is_cow_tensor(clone))
        arr = np.from_dlpack(ReadOnlyTensorWrapper(clone))
        self.assertFalse(arr.flags.writeable)
        self.assertTrue(torch._C._is_cow_tensor(clone))


if __name__ == "__main__":
    run_tests()
