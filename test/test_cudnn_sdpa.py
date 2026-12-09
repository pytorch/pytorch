# Owner(s): ["module: sdpa"]

import functools
import os
import re
import subprocess
import sys
import textwrap
import unittest
import warnings

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_cuda import (
    IS_SM90,
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _child_env(**overrides):
    env = dict(os.environ, **overrides)
    for key in ("CI", "TEST_SHOWLOCALS", "DISABLED_TESTS_FILE"):
        env.pop(key, None)
    return env


RAGGED_TESTS_SUPPORTED = (
    PLATFORM_SUPPORTS_CUDNN_ATTENTION
    and IS_SM90
    and torch.backends.cudnn.version() >= 92500
)
RAGGED_TESTS_SKIP_REASON = (
    "cuDNN SDPA ragged plan coverage requires SM90 and cuDNN 9.25+"
)


def cudnn_sdpa_subprocess(fn=None, *, avoid_recompile="1", cache_debug=False):
    if fn is None:
        return functools.partial(
            cudnn_sdpa_subprocess,
            avoid_recompile=avoid_recompile,
            cache_debug=cache_debug,
        )

    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if os.environ.get("PYTORCH_CUDNN_SDPA_TEST_CHILD") == "1":
            return fn(self, *args, **kwargs)
        env = _child_env(
            PYTORCH_CUDNN_SDPA_TEST_CHILD="1",
        )
        if avoid_recompile is None:
            env.pop("TORCH_CUDNN_SDPA_AVOID_RECOMPILE", None)
        else:
            env["TORCH_CUDNN_SDPA_AVOID_RECOMPILE"] = avoid_recompile
        if cache_debug:
            env["TORCH_CUDNN_SDPA_CACHE_DEBUG"] = "1"
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                f"{type(self).__name__}.{self._testMethodName}",
                "-v",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stderr = self._remove_ansi_escape(result.stderr)
        if re.search(r"^OK \(skipped=1\)$", stderr, re.MULTILINE):
            self.skipTest(stderr.strip())

    return wrapped


@unittest.skipUnless(PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention required")
class TestCudnnSDPA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def check_decode_support(self, device):
        with torch.cuda.device(device):
            if torch._C._is_cudnn_attention_decode_disabled():
                self.skipTest(
                    "cuDNN decode is disabled on this Blackwell/runtime combination"
                )

    @parametrize("causal", [False, True])
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("training", [False, True])
    @parametrize("gqa", [False, True])
    @parametrize("sq", [1, 129])
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_packed_forward_backward(self, device, dtype, training, gqa, sq, causal):
        major, _ = torch.cuda.get_device_capability(device)
        cudnn_version = torch.backends.cudnn.version()
        dense_backward = training and major in (8, 12)
        if cudnn_version < 91801:
            self.skipTest("packed cuDNN SDPA coverage requires cuDNN 9.18.1+")
        if training and not dense_backward and not RAGGED_TESTS_SUPPORTED:
            self.skipTest(RAGGED_TESTS_SKIP_REASON)
        if sq == 1:
            self.check_decode_support(device)

        torch.manual_seed(1234)
        forward_tol = 0.025 if dtype == torch.bfloat16 else 0.005
        backward_tol = 0.04 if dtype == torch.bfloat16 else 0.01
        hk = 2 if gqa else 4
        decode = gqa and sq == 1 and not training
        if gqa and sq == 1 and training:
            # Training before cuDNN 9.27 shares the minimum GQA query bound of 2.
            lengths = ((1, 257), (2, 258), (1, 259))
        else:
            lengths = ((1, 300), (1, 301)) if decode else ((sq, 257), (sq, 258))
        value_dims = (64, 128) if decode else (64,) if dense_backward else (128,)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            for value_dim in value_dims:
                for actual_sq, sk in lengths:
                    tensors = [
                        torch.randn(2, s, h, d, device=device, dtype=dtype)
                        .transpose(1, 2)
                        .requires_grad_(training)
                        for s, h, d in (
                            (actual_sq, 4, 64),
                            (sk, hk, 64),
                            (sk, hk, value_dim),
                        )
                    ]
                    refs = [
                        t.detach().float().cpu().requires_grad_(training)
                        for t in tensors
                    ]
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        actual = F.scaled_dot_product_attention(
                            *tensors, enable_gqa=gqa, is_causal=causal
                        )
                    expected = F.scaled_dot_product_attention(
                        *refs, enable_gqa=gqa, is_causal=causal
                    )
                    self.assertEqual(
                        actual.float().cpu(),
                        expected,
                        atol=forward_tol,
                        rtol=forward_tol,
                    )
                    if training:
                        grad = torch.randn_like(actual)
                        actual.backward(grad)
                        expected.backward(grad.float().cpu())
                        for tensor, ref in zip(tensors, refs):
                            self.assertEqual(
                                tensor.grad.float().cpu(),
                                ref.grad,
                                atol=backward_tol,
                                rtol=backward_tol,
                            )
        messages = [
            str(w.message) for w in recorded if "cuDNN SDPA cache:" in str(w.message)
        ]
        if dense_backward:
            backward_messages = [m for m in messages if "direction=backward" in m]
            self.assertTrue(backward_messages, messages)
            self.assertTrue(all("mode=dense" in m for m in backward_messages), messages)
            return
        expected_counts = (
            "size=2 hits=2 misses=2"
            if decode
            else "size=2 hits=1 misses=2"
            if gqa and sq == 1 and training and cudnn_version >= 92700
            else f"size=1 hits={len(lengths) - 1} misses=1"
        )
        for direction in ("forward", "backward") if training else ("forward",):
            self.assertTrue(
                any(
                    expected_counts in message
                    and f"direction={direction} mode=ragged" in message
                    for message in messages
                ),
                messages,
            )

    @cudnn_sdpa_subprocess
    def test_dropout_uses_dense_contract(self, device):
        if 91100 < torch.backends.cudnn.version() < 91400:
            self.skipTest("cuDNN SDPA dropout requires cuDNN <= 9.11.0 or >= 9.14.0")
        q, k, v = [
            torch.randn(2, length, 4, 64, device=device, dtype=torch.float16)
            .transpose(1, 2)
            .requires_grad_()
            for length in (129, 257, 257)
        ]
        op = torch.ops.aten._scaled_dot_product_cudnn_attention.default
        args = (q, k, v, None, True, 0.125, False, False)
        torch.manual_seed(123)
        actual = op(*args)
        torch.manual_seed(123)
        repeated = op(*args)
        self.assertEqual(actual[0], repeated[0], atol=0, rtol=0)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(actual[1].stride(), fake[1].stride())
        actual[0].sum().backward()
        for tensor in (q, k, v):
            self.assertTrue(torch.isfinite(tensor.grad).all().item())

    @parametrize("heads", [1, 4])
    @parametrize("sq", [1, 129])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_lse_meta_layout(self, device, heads, sq):
        if sq == 1:
            self.check_decode_support(device)
        import torch.nn.functional as F
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.nn.attention import sdpa_kernel, SDPBackend

        tensors = [
            torch.randn(2, length, heads, 64, device=device, dtype=torch.float16)
            .transpose(1, 2)
            .requires_grad_()
            for length in (sq, 257, 257)
        ]
        q, k, v = tensors
        refs = [t.detach().float().cpu().requires_grad_() for t in tensors]
        op = torch.ops.aten._scaled_dot_product_cudnn_attention.default
        args = (q, k, v, None, True, 0.0, False, False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual = op(*args)
            grad = torch.randn_like(actual[0])
            actual[0].backward(grad)
        messages = [
            str(w.message) for w in caught if "cuDNN SDPA cache:" in str(w.message)
        ]
        self.assertTrue(messages)
        self.assertTrue(all("mode=ragged" in m for m in messages), messages)
        for direction in ("forward", "backward"):
            self.assertTrue(
                any(f"direction={direction}" in m for m in messages), messages
            )
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        # CUDA and meta may choose different strides for a singleton query axis.
        if sq > 1:
            self.assertEqual(actual[0].stride(), fake[0].stride())
        self.assertEqual(actual[1].stride(), fake[1].stride())
        scores = q.detach().float().cpu() @ k.detach().float().cpu().transpose(-2, -1)
        expected_lse = (scores * q.size(-1) ** -0.5).logsumexp(-1)
        actual_lse = actual[1].squeeze(-1).cpu()
        self.assertEqual(actual_lse, expected_lse, atol=1e-4, rtol=1e-4)
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(*refs)
        self.assertEqual(actual[0].float().cpu(), expected, atol=0.005, rtol=0.005)
        expected.backward(grad.float().cpu())
        for tensor, ref in zip(tensors, refs):
            self.assertEqual(tensor.grad.float().cpu(), ref.grad, atol=0.01, rtol=0.01)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "CUDA Triton required")
    @parametrize("layout", ["packed", "capacity"])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_compiled_training(self, device, layout):
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        def fn(q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                for sq, sk in ((129, 257), (130, 258)):
                    tensors = []
                    for length, capacity in ((sq, 256), (sk, 512), (sk, 512)):
                        if layout == "packed":
                            t = torch.randn(
                                2, length, 4, 64, device=device, dtype=torch.float16
                            ).transpose(1, 2)
                        else:
                            t = torch.randn(
                                2, 4, capacity, 64, device=device, dtype=torch.float16
                            )[:, :, :length, :]
                        tensors.append(t.requires_grad_())
                    refs = [t.detach().float().cpu().requires_grad_() for t in tensors]
                    actual = compiled(*tensors)
                    with sdpa_kernel(SDPBackend.MATH):
                        expected = fn(*refs)
                    self.assertEqual(
                        actual.float().cpu(), expected, atol=0.005, rtol=0.005
                    )
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad.float().cpu())
                    for tensor, ref in zip(tensors, refs):
                        self.assertEqual(
                            tensor.grad.float().cpu(), ref.grad, atol=0.005, rtol=0.005
                        )
        messages = [
            str(w.message) for w in caught if "cuDNN SDPA cache:" in str(w.message)
        ]
        self.assertTrue(messages)
        self.assertTrue(all("mode=ragged" in m for m in messages), messages)
        for direction in ("forward", "backward"):
            self.assertTrue(
                any(f"direction={direction}" in m for m in messages), messages
            )

    @parametrize("gqa", [False, True])
    @parametrize("training", [False, True])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_bucket_cache_reuse(self, device, training, gqa):
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        if gqa:
            self.check_decode_support(device)
        lengths = (
            ((1, 257), (2, 258), (1, 259))
            if gqa
            else ((129, 257), (130, 258), (131, 259))
        )
        hk = 2 if gqa else 4
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                for sq, sk in lengths:
                    tensors = [
                        torch.randn(2, s, h, 64, device=device, dtype=torch.float16)
                        .transpose(1, 2)
                        .requires_grad_(training)
                        for s, h in ((sq, 4), (sk, hk), (sk, hk))
                    ]
                    out = F.scaled_dot_product_attention(*tensors, enable_gqa=gqa)
                    if training:
                        out.sum().backward()
            torch.cuda.synchronize(device)
        messages = "\n".join(str(w.message) for w in recorded)
        if gqa and (not training or torch.backends.cudnn.version() >= 92700):
            self.assertIn("size=2 hits=1 misses=2", messages)
        else:
            self.assertIn("size=1 hits=2 misses=1", messages)
            self.assertNotIn("size=2", messages)

    @parametrize("layout", ["packed", "bhsd", "capacity"])
    @parametrize("kind", ["bias", "fp32", "boolean", "key_padding", "fully_masked"])
    @parametrize("gqa", [False, True])
    @cudnn_sdpa_subprocess
    def test_masked_forward_backward(self, device, kind, gqa, layout):
        dtype = torch.float16
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        forward_tol = 0.005
        backward_tol = 0.01
        for sq, sk in ((129, 257), (130, 258)):
            hk = 2 if gqa else 4
            tensors = []
            for length, heads, capacity in ((sq, 4, 256), (sk, hk, 512), (sk, hk, 512)):
                if layout == "packed":
                    t = torch.randn(
                        2, length, heads, 64, device=device, dtype=dtype
                    ).transpose(1, 2)
                elif layout == "bhsd":
                    t = torch.randn(2, heads, length, 64, device=device, dtype=dtype)
                else:
                    t = torch.randn(2, heads, capacity, 64, device=device, dtype=dtype)[
                        :, :, :length, :
                    ]
                tensors.append(t.requires_grad_())
            refs = [t.detach().float().cpu().requires_grad_() for t in tensors]
            shape = (
                2 if kind in ("bias", "key_padding") else 1,
                4 if kind == "fp32" else 1,
                1 if kind == "key_padding" else sq,
                sk,
            )
            if kind in ("boolean", "fully_masked", "key_padding"):
                bias = torch.rand(shape, device=device) > 0.25
                bias[..., 0] = True
                if kind == "fully_masked":
                    bias[..., 0, :] = False
            else:
                bias = (
                    torch.randn(
                        shape,
                        device=device,
                        dtype=torch.float32 if kind == "fp32" else dtype,
                    )
                    * 0.2
                )
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                actual = F.scaled_dot_product_attention(
                    *tensors, attn_mask=bias, enable_gqa=gqa
                )
            ref_bias = bias.cpu() if bias.dtype == torch.bool else bias.float().cpu()
            expected = F.scaled_dot_product_attention(
                *refs, attn_mask=ref_bias, enable_gqa=gqa
            )
            self.assertEqual(
                actual.float().cpu(), expected, atol=forward_tol, rtol=forward_tol
            )
            grad = torch.randn_like(actual)
            actual.backward(grad)
            expected.backward(grad.float().cpu())
            for tensor, ref in zip(tensors, refs):
                self.assertEqual(
                    tensor.grad.float().cpu(),
                    ref.grad,
                    atol=backward_tol,
                    rtol=backward_tol,
                )

    @parametrize("layout", ["bhsd", "capacity", "mixed"])
    @parametrize("gqa", [False, True])
    @parametrize("training", [False, True])
    @cudnn_sdpa_subprocess(avoid_recompile="0")
    def test_layout_forward_backward(self, device, layout, gqa, training):
        dtype = torch.bfloat16
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        forward_tol = 0.025
        backward_tol = 0.04
        for sq, sk in ((129, 257), (130, 258)):
            hk = 2 if gqa else 4
            tensors = []
            for index, (length, heads, capacity) in enumerate(
                ((sq, 4, 256), (sk, hk, 512), (sk, hk, 512))
            ):
                if layout == "bhsd":
                    t = torch.randn(2, heads, length, 64, device=device, dtype=dtype)
                elif layout == "mixed" and index == 0:
                    t = torch.randn(
                        2, length, heads, 64, device=device, dtype=dtype
                    ).transpose(1, 2)
                else:
                    buf = torch.randn(
                        2, heads, capacity, 64, device=device, dtype=dtype
                    )
                    buf[:, :, length:, :] = float("nan")
                    t = buf[:, :, :length, :]
                tensors.append(t.requires_grad_(training))
            refs = [t.detach().float().cpu().requires_grad_(training) for t in tensors]
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                actual = F.scaled_dot_product_attention(*tensors, enable_gqa=gqa)
            expected = F.scaled_dot_product_attention(*refs, enable_gqa=gqa)
            self.assertEqual(
                actual.float().cpu(), expected, atol=forward_tol, rtol=forward_tol
            )
            if training:
                grad = torch.randn_like(actual)
                actual.backward(grad)
                expected.backward(grad.float().cpu())
                for tensor, ref in zip(tensors, refs):
                    self.assertEqual(
                        tensor.grad.float().cpu(),
                        ref.grad,
                        atol=backward_tol,
                        rtol=backward_tol,
                    )

    @parametrize("layout", ["bhsd", "capacity", "mixed"])
    @parametrize("gqa", [False, True])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_layout_cache_reuse(self, device, layout, gqa):
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        hk = 2 if gqa else 4
        make_tensor = functools.partial(torch.randn, device=device, dtype=torch.float16)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                for sq, sk in ((129, 257), (130, 258), (131, 259)):
                    tensors = []
                    sizes = ((sq, 4, 256), (sk, hk, 512), (sk, hk, 512))
                    for index, (length, heads, capacity) in enumerate(sizes):
                        if layout == "bhsd":
                            t = make_tensor(2, heads, length, 64)
                        elif layout == "mixed" and index == 0:
                            t = make_tensor(2, length, heads, 64).transpose(1, 2)
                        else:
                            t = make_tensor(2, heads, capacity, 64)[:, :, :length, :]
                        tensors.append(t.requires_grad_())
                    out = F.scaled_dot_product_attention(*tensors, enable_gqa=gqa)
                    out.sum().backward()
            torch.cuda.synchronize(device)
        messages = "\n".join(str(w.message) for w in recorded)
        if layout == "bhsd" and gqa:
            self.assertIn("size=2 hits=0 misses=3", messages)
        else:
            self.assertIn("size=1 hits=2 misses=1", messages)
            self.assertNotIn("size=2", messages)

    def run_automatic_policy(self, device, dynamic, layout, mask, gqa, training):
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            for i in range(6):
                sq, sk = (129 + i, 257 + i) if dynamic else (129, 257)
                tensors = []
                for length, heads in (
                    (sq, 4),
                    (sk, 2 if gqa else 4),
                    (sk, 2 if gqa else 4),
                ):
                    t = torch.randn(
                        2, length, heads, 64, device=device, dtype=torch.float16
                    ).transpose(1, 2)
                    t = t if layout == "packed" else t.contiguous()
                    tensors.append(t.detach().requires_grad_(training))
                bias = None
                if mask == "boolean":
                    bias = torch.rand(2, 1, 1, sk, device=device) > 0.25
                    bias[..., 0] = True
                elif mask == "fp32":
                    bias = torch.randn(1, 4, sq, sk, device=device) * 0.2
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    actual = F.scaled_dot_product_attention(
                        *tensors, attn_mask=bias, enable_gqa=gqa
                    )
                refs = [
                    t.detach().float().cpu().requires_grad_(training) for t in tensors
                ]
                with sdpa_kernel(SDPBackend.MATH):
                    expected = F.scaled_dot_product_attention(
                        *refs,
                        attn_mask=None if bias is None else bias.cpu(),
                        enable_gqa=gqa,
                    )
                self.assertEqual(actual.float().cpu(), expected, atol=0.005, rtol=0.005)
                if training:
                    grad = torch.randn_like(actual)
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        actual.backward(grad)
                    expected.backward(grad.float().cpu())
                    for t, ref in zip(tensors, refs):
                        self.assertEqual(
                            t.grad.float().cpu(), ref.grad, atol=0.01, rtol=0.01
                        )
            torch.cuda.synchronize(device)
        return [str(w.message) for w in recorded]

    @parametrize("layout", ["packed", "bhsd"])
    @parametrize("mask", ["none", "boolean", "fp32"])
    @parametrize("gqa", [False, True])
    @parametrize("training", [False, True])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(avoid_recompile=None, cache_debug=True)
    def test_automatic_bucket_policy(self, device, layout, mask, gqa, training):
        messages = self.run_automatic_policy(device, True, layout, mask, gqa, training)
        expect_dense = layout == "bhsd" and (gqa or mask != "none")
        if expect_dense:
            self.assertNotIn("mode=ragged", "\n".join(messages))
        counts = "size=5 hits=0 misses=6" if expect_dense else "size=4 hits=2 misses=7"
        mode = "dense" if expect_dense else "ragged"
        for direction in ("forward", "backward") if training else ("forward",):
            self.assertTrue(
                any(
                    counts in m and f"direction={direction} mode={mode}" in m
                    for m in messages
                ),
                messages,
            )

    @parametrize("training", [False, True])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(avoid_recompile=None, cache_debug=True)
    def test_automatic_keeps_exact_plans(self, device, training):
        messages = self.run_automatic_policy(
            device, False, "packed", "none", False, training
        )
        for direction in ("forward", "backward") if training else ("forward",):
            self.assertTrue(
                any(
                    "size=1 hits=5 misses=1" in m
                    and f"direction={direction} mode=dense" in m
                    for m in messages
                ),
                messages,
            )

    @parametrize("kind", ["bias", "key_padding"])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_mask_layout_cache_reuse(self, device, kind):
        import torch.nn.functional as F

        rows = 1 if kind == "key_padding" else 256
        base = torch.randn(1, 1, rows, 512, device=device, dtype=torch.float16) * 0.2
        lengths = ((256, 512), (129, 257), (256, 512), (130, 258), (256, 512))
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            for index, (sq, sk) in enumerate(lengths):
                tensors = [
                    torch.randn(2, s, 4, 64, device=device, dtype=torch.float16)
                    .transpose(1, 2)
                    .requires_grad_()
                    for s in (sq, sk, sk)
                ]
                refs = [t.detach().float().cpu().requires_grad_() for t in tensors]
                mask_rows = 1 if kind == "key_padding" else sq
                if index == 0:
                    # Unused singleton strides must not distinguish alias/copy keys.
                    bias = base.as_strided(base.shape, (3, 5, 512, 1))
                elif index == 2:
                    bias = (
                        torch.randn(
                            1, 1, mask_rows, sk * 2, device=device, dtype=torch.float16
                        )
                        * 0.2
                    )[..., ::2]
                    bias = bias.as_strided(bias.shape, (3, 5, sk * 2, 2))
                elif index == 4:
                    base.neg_()
                    bias = base
                else:
                    bias = (
                        torch.randn(
                            1, 1, mask_rows, sk, device=device, dtype=torch.float16
                        )
                        * 0.2
                    )
                actual = torch.ops.aten._scaled_dot_product_cudnn_attention(
                    *tensors, bias, True
                )[0]
                expected = F.scaled_dot_product_attention(
                    *refs, attn_mask=bias.float().cpu()
                )
                self.assertEqual(actual.float().cpu(), expected, atol=0.005, rtol=0.005)
                grad = torch.randn_like(actual)
                actual.backward(grad)
                expected.backward(grad.float().cpu())
                for tensor, ref in zip(tensors, refs):
                    self.assertEqual(
                        tensor.grad.float().cpu(), ref.grad, atol=0.01, rtol=0.01
                    )
        messages = "\n".join(str(w.message) for w in recorded)
        self.assertEqual(messages.count("size=1 hits=4 misses=1"), 2)
        self.assertNotIn("size=2", messages)

    @unittest.skipUnless(torch.profiler.kineto_available(), "Kineto profiling required")
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("batch_heads", [(2, 4), (1, 4), (2, 1)])
    @parametrize("kind", ["per_batch", "per_head", "key_padding", "broadcast", "full"])
    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @cudnn_sdpa_subprocess(cache_debug=True)
    def test_mask_folding_without_expansion(self, device, dtype, batch_heads, kind):
        self._check_mask_folding_without_expansion(
            device, dtype, batch_heads, kind, ((32, 128), (33, 129)), False
        )

    @unittest.skipUnless(RAGGED_TESTS_SUPPORTED, RAGGED_TESTS_SKIP_REASON)
    @unittest.skipUnless(torch.profiler.kineto_available(), "Kineto profiling required")
    @parametrize("kind", ["per_batch", "per_head", "key_padding", "broadcast", "full"])
    @cudnn_sdpa_subprocess(avoid_recompile=None, cache_debug=True)
    def test_automatic_mask_folding_without_expansion(self, device, kind):
        self._check_mask_folding_without_expansion(
            device,
            torch.bfloat16,
            (2, 4),
            kind,
            ((33, 65), (34, 66), (35, 67), (36, 68)),
            True,
        )

    def _check_mask_folding_without_expansion(
        self, device, dtype, batch_heads, kind, lengths, automatic
    ):
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from torch.profiler import profile, ProfilerActivity

        batch, heads = batch_heads
        for index, (sq, sk) in enumerate(lengths):
            tensors = [
                torch.randn(
                    batch, heads, length, 64, device=device, dtype=dtype
                ).requires_grad_()
                for length in (sq, sk, sk)
            ]
            refs = [t.detach().float().cpu().requires_grad_() for t in tensors]
            shape = {
                "per_batch": (batch, 1, sq, sk),
                "per_head": (1, heads, sq, sk),
                "key_padding": (batch, 1, 1, sk),
                "broadcast": (1, 1, sq, sk),
                "full": (batch, heads, sq, sk),
            }[kind]
            bias = torch.randn(shape, device=device, dtype=dtype) * 0.2
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                with profile(
                    activities=[ProfilerActivity.CPU],
                    profile_memory=True,
                    record_shapes=True,
                ) as prof:
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        actual = F.scaled_dot_product_attention(
                            *tensors, attn_mask=bias
                        )
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    torch.cuda.synchronize(device)
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(
                    *refs, attn_mask=bias.float().cpu()
                )
            expected.backward(grad.float().cpu())
            tol = 0.04 if dtype == torch.bfloat16 else 0.01
            self.assertEqual(actual.float().cpu(), expected, atol=tol, rtol=tol)
            for tensor, ref in zip(tensors, refs):
                self.assertEqual(
                    tensor.grad.float().cpu(), ref.grad, atol=tol, rtol=tol
                )
            expanded_shape = [batch, heads, shape[2], sk]
            for event in prof.events():
                if (
                    sk != 128
                    and event.name == "aten::clone"
                    and event.input_shapes
                    and event.input_shapes[0] == expanded_shape
                ):
                    self.assertEqual(event.device_memory_usage, 0, str(event))
            foldable = batch == 1 or heads == 1 or kind in ("broadcast", "full")
            ragged = (foldable and (not automatic or index >= 3)) or (
                not automatic and sq == 32
            )
            mode = "ragged" if ragged else "dense"
            messages = [str(w.message) for w in recorded]
            for direction in ("forward", "backward"):
                self.assertTrue(
                    any(
                        f"direction={direction}" in m and f"mode={mode}" in m
                        for m in messages
                    ),
                    messages,
                )

    def test_failed_build_does_not_poison_cache(self, device):
        code = textwrap.dedent("""
            import sys
            import torch
            q = torch.randn(2, 3, 16, 64, device=sys.argv[1], dtype=torch.float16)
            k = torch.randn(2, 2, 32, 64, device=sys.argv[1], dtype=torch.float16)
            for _ in range(2):
                try:
                    torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, k, None, True)
                except RuntimeError:
                    continue
                raise AssertionError('Invalid GQA head ratio unexpectedly accepted')
        """)
        env = _child_env(
            TORCH_CUDNN_SDPA_CACHE_DEBUG="1",
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="0",
        )
        result = subprocess.run(
            [sys.executable, "-c", code, device],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("size=0 hits=0 misses=2", result.stderr)


instantiate_device_type_tests(TestCudnnSDPA, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
