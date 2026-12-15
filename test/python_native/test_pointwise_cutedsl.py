# Owner(s): ["module: dsl-native-ops"]

from __future__ import annotations

from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

import math
import re
import unittest

import torch
from torch._native.cutedsl import config as _CFG
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    TestCase,
)
from torch.testing._internal.cutedsl_utils import enable_pointwise_test_device


def _disabled() -> AbstractContextManager[None]:
    return torch.backends.python_native.cutedsl.disabled()


def _random_bits(
    shape: tuple[int, ...], dtype: torch.dtype, *, device: str, offset: int = 0
) -> torch.Tensor:
    numel = math.prod(shape)
    storage = torch.empty(numel + offset, device=device, dtype=dtype)
    storage.as_strided((storage.numel(),), (1,)).view(torch.uint8).random_(256)
    if offset:
        storage = storage[offset:]
    return storage.view(shape)


def _storage_bytes(value: torch.Tensor) -> torch.Tensor:
    return value.as_strided((value.numel(),), (1,)).view(torch.uint8)


def _quantized_storage_bytes(value: torch.Tensor) -> torch.Tensor:
    pack = 1
    if value.dtype is torch.quint4x2:
        pack = 2
    elif value.dtype is torch.quint2x4:
        pack = 4
    offset = value.storage_offset() * value.element_size() // pack
    size = (value.numel() * value.element_size() + pack - 1) // pack
    view = torch.empty(0, device=value.device, dtype=torch.uint8)
    return view.set_(value.untyped_storage(), offset, (size,), (1,))


def _unpack_quantized(value: torch.Tensor, bits: int, pack: int) -> torch.Tensor:
    raw = _quantized_storage_bytes(value).cpu().tolist()
    values = [
        (raw[i // pack] >> ((i % pack) * bits)) & ((1 << bits) - 1)
        for i in range(value.numel())
    ]
    return torch.tensor(values, dtype=torch.uint8).view(value.shape)


def _packed_transpose_reference(
    base: torch.Tensor, dims: tuple[int, int], bits: int, pack: int
) -> torch.Tensor:
    values = _unpack_quantized(base, bits, pack)
    values = values.transpose(*dims).contiguous().view(-1).tolist()
    result = [0] * ((len(values) + pack - 1) // pack)
    for i, value in enumerate(values):
        result[i // pack] |= value << ((i % pack) * bits)
    return torch.tensor(result, device=base.device, dtype=torch.uint8)


@unittest.skipUnless(TEST_CUDA, "CUDA required")
@skipIfNoCuteDSL
class TestCuTeDSLTranspose(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("normalize", (False, True))
    def test_transpose_payload_block_ownership(
        self, device: str, normalize: bool
    ) -> None:
        import cutlass
        import cutlass.cute as cute

        from torch._native.cutedsl import launch
        from torch._native.cutedsl.dtypes import torch2cute
        from torch._native.ops.pointwise.transpose_copy import (
            _PAYLOAD_THREADS,
            _PayloadTranspose,
        )

        dtype = torch.int8 if normalize else torch.float32
        src = torch.arange(516, device=device).to(dtype).view(-1, 1)
        dst = torch.full_like(src, -7)
        op = _PayloadTranspose(torch2cute[dtype], 1, normalize, False)

        @cute.jit
        def one_block(src: Any, dst: Any, stream: Any) -> None:
            divisors = tuple(
                cute.FastDivmodDivisorV2(cutlass.Int32(v)) for v in (2, 1, 2, 129, 1)
            )
            op.kernel(
                src,
                dst,
                divisors,
                cutlass.Int32(129),
                cutlass.Int32(4),
                cutlass.Int32(1),
            ).launch(grid=[1, 1, 1], block=[_PAYLOAD_THREADS, 1, 1], stream=stream)

        fake_src = launch.fake_compact(torch2cute[dtype], (516, 1), align=16)
        fake_dst = launch.fake_compact(torch2cute[dtype], (516, 1), align=16)
        compiled = launch.compile_kernel(
            one_block, fake_src, fake_dst, cute.runtime.make_fake_stream()
        )
        compiled(launch.read_only(src), dst, launch.stream())
        with _disabled():
            expected = torch.full_like(dst, -7)
            row = src[:129]
            expected[:129] = (row != 0).to(dtype) if normalize else row
            self.assertEqual(dst, expected, atol=0, rtol=0)

    @parametrize(
        "dtype,shapes",
        (
            (torch.float32, ((2, 5, 2, 3, 7), (2, 9, 2, 7, 11))),
            (torch.uint16, ((2, 512, 2, 2048, 1), (2, 1024, 2, 1024, 1))),
        ),
    )
    def test_transpose_copy_reuses_runtime_geometry(
        self, device: str, dtype: torch.dtype, shapes: tuple[tuple[int, ...], ...]
    ) -> None:
        from torch._native.ops.pointwise import transpose_copy

        cached = None
        for shape in shapes:
            outer, a, middle, b, inner = shape
            with _disabled():
                src = _random_bits(shape, dtype, device=device).transpose(1, 3)
                expected = src.contiguous()
                target = torch.empty_like(expected)
            transpose_copy.run(
                src, target, (outer, b, middle, a, inner, dtype.itemsize)
            )
            with _disabled():
                self.assertEqual(
                    _storage_bytes(target), _storage_bytes(expected), atol=0, rtol=0
                )
            if cached is None:
                cached = len(transpose_copy._PLANS)
            self.assertEqual(len(transpose_copy._PLANS), cached)


@unittest.skipUnless(TEST_CUDA, "CUDA required")
@skipIfNoCuteDSL
class TestCuTeDSLPointwise(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        super().setUp()
        enable_pointwise_test_device(self)
        from torch._native import cutedsl_utils as cu

        if cu.check_native_jit_disabled() or not cu._version_is_ok():
            self.skipTest("registered pointwise tests require supported CuTeDSL JIT")
        if torch.version.hip is not None:
            self.skipTest("pointwise overrides require CUDA")
        if (
            torch.cuda.get_device_capability()
            not in _CFG.POINTWISE_OVERRIDE_CAPABILITIES
        ):
            self.skipTest("pointwise overrides require a supported architecture")

    def _check_transpose_shell_error(self, device: str, dtype: torch.dtype) -> None:
        src = _random_bits((5, 3), dtype, device=device).t()
        target = torch.empty(src.shape, dtype=dtype, device=device)
        self._assert_native_error(lambda: target.copy_(src))

    def test_transpose_metadata_cache_is_bounded(self, device: str) -> None:
        from torch._native.cutedsl.config import POINTWISE_HOST_CACHE_LIMIT
        from torch._native.ops.pointwise import overrides

        limit = POINTWISE_HOST_CACHE_LIMIT
        with overrides._TRANSPOSE_SPECS_LOCK:
            cache = overrides._TRANSPOSE_SPECS
            saved = cache.copy()
            cache.clear()
            try:
                first = None
                for i, rows in enumerate((*range(2, limit + 3), 2)):
                    with _disabled():
                        base = torch.empty(6 * rows, device=device, dtype=torch.int64)
                        src = base.view(2, rows, 3).transpose(0, 1)
                        target = torch.empty(src.shape, dtype=src.dtype, device=device)
                    spec = overrides._transpose_iterator_spec(target, src)
                    self.assertIsNotNone(spec)
                    self.assertEqual(len(cache), min(i + 1, limit))
                    if i == 0:
                        first = next(iter(cache))
                    elif i == limit:
                        self.assertNotIn(first, cache)
                self.assertIn(first, cache)
            finally:
                cache.clear()
                cache.update(saved)

    @parametrize(
        "dtype,bits,pack",
        ((torch.quint4x2, 4, 2), (torch.quint2x4, 2, 4)),
    )
    def test_transpose_copy_packed_preserves_backing_elements(
        self, device: str, dtype: torch.dtype, bits: int, pack: int
    ) -> None:
        from torch._native.ops.pointwise import transpose_copy

        cached = None
        offset = pack
        for shape in ((5, 3), (7, 5)):
            numel = math.prod(shape)
            backing = torch._empty_affine_quantized(
                (numel + 5 + offset,),
                scale=0.125,
                zero_point=3,
                dtype=dtype,
                device=device,
            )
            base = torch._empty_affine_quantized(
                shape, scale=0.125, zero_point=3, dtype=dtype, device=device
            )
            _quantized_storage_bytes(backing).fill_(0xA5)
            _quantized_storage_bytes(base).random_(256)
            expected = _unpack_quantized(backing, bits, pack)
            expected[offset : offset + numel] = (
                _unpack_quantized(base, bits, pack).t().reshape(-1)
            )
            target = backing[offset : offset + numel].view(*reversed(shape))
            self.assertIs(
                transpose_copy.run(base.t(), target, (1, shape[1], 1, shape[0], 1, 1)),
                target,
            )
            with _disabled():
                self.assertEqual(_unpack_quantized(backing, bits, pack), expected)
            if cached is None:
                cached = len(transpose_copy._PLANS)
            self.assertEqual(len(transpose_copy._PLANS), cached)

    @parametrize("dtype,bits,pack", ((torch.quint4x2, 4, 2), (torch.quint2x4, 2, 4)))
    @parametrize("shape", ((5, 7, 8), (3, 5)))
    def test_transpose_copy_packed_quantized_bitwise(
        self,
        device: str,
        dtype: torch.dtype,
        bits: int,
        pack: int,
        shape: tuple[int, ...],
    ) -> None:
        base = torch._empty_affine_quantized(
            shape, scale=0.125, zero_point=3, dtype=dtype, device=device
        )
        _quantized_storage_bytes(base).random_(256)
        src = base.transpose(0, 1)
        ref = _packed_transpose_reference(base, (0, 1), bits, pack)
        got = torch.empty_like(src, memory_format=torch.contiguous_format).copy_(src)
        self.assertEqual(got.shape, src.shape)
        self.assertEqual(got.dtype, src.dtype)
        self.assertEqual(got.device, src.device)
        self.assertTrue(got.is_contiguous())
        with _disabled():
            self.assertEqual(got.qscheme(), src.qscheme())
            self.assertEqual(got.q_scale(), src.q_scale())
            self.assertEqual(got.q_zero_point(), src.q_zero_point())
            actual = _quantized_storage_bytes(got)
            if src.numel() % pack:
                mask = (1 << (src.numel() % pack * bits)) - 1
                actual, ref = actual.clone(), ref.clone()
                actual[-1] &= mask
                ref[-1] &= mask
            self.assertEqual(actual, ref)

    def _assert_native_error(self, call: Callable[[], torch.Tensor]) -> None:
        with _disabled(), self.assertRaises(RuntimeError) as native_error:
            call()
        message = str(native_error.exception).split("\nException raised from ", 1)[0]
        with self.assertRaisesRegex(RuntimeError, re.escape(message)):
            call()


instantiate_device_type_tests(TestCuTeDSLTranspose, globals(), only_for=("cuda",))
instantiate_device_type_tests(TestCuTeDSLPointwise, globals(), only_for=("cuda",))

if __name__ == "__main__":
    run_tests()
