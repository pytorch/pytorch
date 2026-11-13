# Owner(s): ["module: intel"]

import warnings
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.attention.experimental._scaled_dot_product_attention_quantized import (
    _scaled_dot_product_attention_quantized,
    DescaleType,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_nn import NNTestCase
from torch.testing._internal.common_utils import parametrize, run_tests


Tolerances = namedtuple("Tolerances", ["atol", "rtol"])
SdpaShape = namedtuple("SdpaShape", ["batch", "num_heads", "seq_len", "head_dim"])


class TestSDPAXpuOnly(NNTestCase):
    @parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
    @parametrize("train", [False])
    def test_onednn_attention_unaligned_input(self, device, dtype, train):
        """Verify that Q/K/V and attn_mask whose data pointers are not 64-byte
        aligned are handled correctly by the OneDNN SDPA forward and backward
        kernels.

        We force misalignment on all four tensors by allocating one extra element
        at the front and slicing it off, shifting the storage offset by one
        element (≤ 4 bytes) — always less than 64 bytes, so the base address is
        guaranteed to be non-64-byte-aligned.
        """
        tol = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)

        batch_size, n_head, q_size, head_dim = 2, 4, 64, 64
        qkv_numel = batch_size * n_head * q_size * head_dim

        def make_unaligned(numel):
            """Return a 1-D tensor of length `numel` whose data_ptr is not
            64-byte aligned, by slicing off a 1-element prefix."""
            t = torch.randn(numel + 1, device=device, dtype=dtype)
            return t[1:]

        # Build misaligned Q, K, V and reshape to (B, H, S, D)
        q = (
            make_unaligned(qkv_numel)
            .view(batch_size, q_size, n_head, head_dim)
            .transpose(1, 2)
        )
        k = (
            make_unaligned(qkv_numel)
            .view(batch_size, q_size, n_head, head_dim)
            .transpose(1, 2)
        )
        v = (
            make_unaligned(qkv_numel)
            .view(batch_size, q_size, n_head, head_dim)
            .transpose(1, 2)
        )

        # Build a misaligned attn_mask of shape (B, 1, 1, S)
        attn_mask = make_unaligned(batch_size * q_size).view(batch_size, 1, 1, q_size)

        # Confirm misalignment so the test is meaningful
        for name, t in [("q", q), ("k", k), ("v", v), ("attn_mask", attn_mask)]:
            self.assertNotEqual(
                t.data_ptr() % 64,
                0,
                msg=lambda msg: (
                    f"{msg}\n{name} is unexpectedly 64-byte aligned; "
                    "the misalignment premise of this test is invalid"
                ),
            )

        q2 = q.clone().float()
        k2 = k.clone().float()
        v2 = v.clone().float()
        attn_mask2 = attn_mask.float()

        if train:
            q = q.detach().requires_grad_(True)
            k = k.detach().requires_grad_(True)
            v = v.detach().requires_grad_(True)
            q2 = q2.detach().requires_grad_(True)
            k2 = k2.detach().requires_grad_(True)
            v2 = v2.detach().requires_grad_(True)

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                q2, k2, v2, attn_mask=attn_mask2, dropout_p=0.0, is_causal=False
            )

        if dtype in [torch.float16, torch.bfloat16]:
            math_ref = math_ref.to(dtype)

        self.assertEqual(actual, math_ref, atol=tol.atol, rtol=tol.rtol)

        if train:
            loss = torch.mean(actual)
            loss_ref = torch.mean(math_ref)
            loss.backward()
            loss_ref.backward()

            grad_q_actual, grad_k_actual, grad_v_actual = q.grad, k.grad, v.grad
            grad_q_ref, grad_k_ref, grad_v_ref = q2.grad, k2.grad, v2.grad
            if dtype in [torch.float16, torch.bfloat16]:
                grad_q_ref = grad_q_ref.to(dtype)
                grad_k_ref = grad_k_ref.to(dtype)
                grad_v_ref = grad_v_ref.to(dtype)

            self.assertEqual(grad_q_actual, grad_q_ref, atol=tol.atol, rtol=tol.rtol)
            self.assertEqual(grad_k_actual, grad_k_ref, atol=tol.atol, rtol=tol.rtol)
            self.assertEqual(grad_v_actual, grad_v_ref, atol=tol.atol, rtol=tol.rtol)

    @parametrize("dtype", [torch.half, torch.bfloat16])
    def test_onednn_attention_broadcast_mask_gqa(self, device, dtype):
        """Verify SDPA with GQA (grouped query attention) and a broadcast
        attn_mask works correctly.

        The attn_mask is broadcast across batch and head dimensions via
        as_strided, which is a common pattern in real models. Combined with
        GQA (query_heads > key_value_heads), this exercises the broadcast +
        GQA code path in the OneDNN backend.
        """
        tol = Tolerances(1e-2, 1e-2)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)

        batch_size = 1
        query_heads = 2
        key_value_heads = 1
        seq_len = 128
        head_dim = 128

        torch.manual_seed(0)
        query = torch.randn(
            batch_size, query_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        key = torch.randn(
            batch_size, key_value_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        value = torch.randn(
            batch_size, key_value_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        # Broadcast mask: base shape (seq_len,) expanded to (B, H, S, S) via stride (0,0,0,1)
        attn_mask_base = torch.linspace(
            0.1766357421875, 0.73828125, seq_len, device=device, dtype=dtype
        )
        attn_mask = torch.as_strided(
            attn_mask_base,
            (batch_size, query_heads, seq_len, seq_len),
            (0, 0, 0, 1),
        )
        scale = head_dim**-0.5

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
                enable_gqa=True,
            )

        # Math reference: expand K/V to match query heads for manual computation
        key_expanded = key.expand(batch_size, query_heads, seq_len, head_dim)
        value_expanded = value.expand(batch_size, query_heads, seq_len, head_dim)
        attn_mask_contig = attn_mask.expand(
            batch_size, query_heads, seq_len, seq_len
        ).contiguous()

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(
                query.contiguous(),
                key_expanded.contiguous(),
                value_expanded.contiguous(),
                attn_mask=attn_mask_contig,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )

        self.assertEqual(actual, expected, atol=tol.atol, rtol=tol.rtol)

    @parametrize("dtype", [torch.half, torch.bfloat16])
    def test_onednn_attention_per_head_mask_gqa(self, device, dtype):
        """Verify SDPA with GQA and a materialized per-head attn_mask of shape
        [batch, num_head_q, seq_q, seq_kv].

        This exercises the GQA reshape path where the mask's head dim equals
        num_head_q and must be split into [group_num, group_size] to align with
        the 5D query view oneDNN expects.
        """
        tol = Tolerances(1e-2, 1e-2)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)

        batch, num_heads, num_kv_heads, seq_len, head_dim = 3, 8, 2, 8, 64
        torch.manual_seed(0)
        query = torch.randn(
            batch, num_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        key = torch.randn(
            batch, num_kv_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        value = torch.randn(
            batch, num_kv_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        attn_mask = torch.randn(
            batch, num_heads, seq_len, seq_len, device=device, dtype=dtype
        )

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, enable_gqa=True
            )

        key_expanded = key.repeat_interleave(num_heads // num_kv_heads, dim=1)
        value_expanded = value.repeat_interleave(num_heads // num_kv_heads, dim=1)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(
                query, key_expanded, value_expanded, attn_mask=attn_mask
            )

        self.assertEqual(actual, expected, atol=tol.atol, rtol=tol.rtol)

    @parametrize("dtype", [torch.half, torch.bfloat16])
    def test_onednn_attention_pure_mqa_without_enable_gqa(self, device, dtype):
        """
        Pure MQA (single shared K/V head, e.g. Falcon-7B) should work on the
        OVERRIDEABLE backend even without enable_gqa=True.
        """
        tol = Tolerances(1e-2, 1e-2)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)

        batch_size = 2
        query_heads = 71
        key_value_heads = 1
        seq_len = 32
        head_dim = 64

        torch.manual_seed(0)
        query = torch.randn(
            batch_size, query_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        key = torch.randn(
            batch_size, key_value_heads, seq_len, head_dim, device=device, dtype=dtype
        )
        value = torch.randn(
            batch_size, key_value_heads, seq_len, head_dim, device=device, dtype=dtype
        )

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False, enable_gqa=False
            )

        key_expanded = key.expand(
            batch_size, query_heads, seq_len, head_dim
        ).contiguous()
        value_expanded = value.expand(
            batch_size, query_heads, seq_len, head_dim
        ).contiguous()
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(
                query, key_expanded, value_expanded, dropout_p=0.0, is_causal=False
            )

        self.assertEqual(actual, expected, atol=tol.atol, rtol=tol.rtol)

    @parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
    def test_sdpa_cow_input(self, device, dtype):
        q = torch.randn(2, 4, 8, 16, device=device, dtype=dtype)
        k = torch.randn(2, 4, 8, 16, device=device, dtype=dtype)
        v = torch.randn(2, 4, 8, 16, device=device, dtype=dtype)
        q_cow = torch._lazy_clone(q)
        k_cow = torch._lazy_clone(k)
        v_cow = torch._lazy_clone(v)
        q_copy, k_copy, v_copy = q_cow.clone(), k_cow.clone(), v_cow.clone()
        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            F.scaled_dot_product_attention(q_cow, k_cow, v_cow)
        self.assertTrue(torch._C._is_cow_tensor(q_cow))
        self.assertTrue(torch._C._is_cow_tensor(k_cow))
        self.assertTrue(torch._C._is_cow_tensor(v_cow))
        self.assertEqual(q_cow, q_copy)
        self.assertEqual(k_cow, k_copy)
        self.assertEqual(v_cow, v_copy)

        # With attn_mask
        mask = torch.zeros(2, 4, 8, 8, device=device, dtype=dtype)
        mask_cow = torch._lazy_clone(mask)
        q_cow = torch._lazy_clone(q)
        k_cow = torch._lazy_clone(k)
        v_cow = torch._lazy_clone(v)
        q_copy, k_copy, v_copy, mask_copy = (
            q_cow.clone(),
            k_cow.clone(),
            v_cow.clone(),
            mask_cow.clone(),
        )
        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            F.scaled_dot_product_attention(q_cow, k_cow, v_cow, attn_mask=mask_cow)
        self.assertTrue(torch._C._is_cow_tensor(q_cow))
        self.assertTrue(torch._C._is_cow_tensor(k_cow))
        self.assertTrue(torch._C._is_cow_tensor(v_cow))
        self.assertTrue(torch._C._is_cow_tensor(mask_cow))
        self.assertEqual(q_cow, q_copy)
        self.assertEqual(k_cow, k_copy)
        self.assertEqual(v_cow, v_copy)
        self.assertEqual(mask_cow, mask_copy)


class TestFP8SDPAXpuOnly(NNTestCase):
    """FP8 scaled dot product attention, i.e.
    _scaled_dot_product_flash_attention_xpu_quantized.

    oneDNN does not support is_causal on the FP8 path yet, so it is only covered
    as a negative test below.
    """

    @staticmethod
    def _fp8(shape, device):
        return torch.randn(shape, dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )

    @staticmethod
    def _descale(batch, heads, device, value=1.0):
        return torch.full((batch, heads), value, dtype=torch.float32, device=device)

    @staticmethod
    def _fp8_sdpa(query, key, value, q_descale, k_descale, v_descale, is_causal=False):
        return _scaled_dot_product_attention_quantized(
            query,
            key,
            value,
            is_causal=is_causal,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            q_descale_type=DescaleType.PER_HEAD,
            k_descale_type=DescaleType.PER_HEAD,
            v_descale_type=DescaleType.PER_HEAD,
        )

    @parametrize("batch", [1, 2])
    @parametrize("seq_len", [512, 1024])
    @parametrize("heads", [4, 8])
    @parametrize("head_dim", [64, 128])
    def test_fp8_attention_forward_runs(self, device, batch, seq_len, heads, head_dim):
        torch.manual_seed(0)
        shape = SdpaShape(batch, heads, seq_len, head_dim)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        descale = self._descale(batch, heads, device)

        with torch.no_grad():
            actual = self._fp8_sdpa(query, key, value, descale, descale, descale)

        self.assertEqual(actual.shape, torch.Size(shape))
        self.assertEqual(actual.dtype, torch.bfloat16)  # FP8 inputs produce bfloat16
        self.assertTrue(torch.isfinite(actual).all())

    def test_fp8_attention_matches_math(self, device):
        """Compare against MATH on the dequantized inputs.

        The kernel additionally round-trips the softmax probs through FP8, which
        the reference does not, hence the loose tolerance.
        """
        tol = Tolerances(0.25, 0.25)
        batch, heads, seq_len, head_dim = 2, 8, 512, 64
        torch.manual_seed(0)
        shape = SdpaShape(batch, heads, seq_len, head_dim)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        descale = self._descale(batch, heads, device)

        with torch.no_grad():
            actual = self._fp8_sdpa(query, key, value, descale, descale, descale)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                expected = F.scaled_dot_product_attention(
                    query.to(torch.bfloat16),
                    key.to(torch.bfloat16),
                    value.to(torch.bfloat16),
                )

        self.assertEqual(actual, expected, atol=tol.atol, rtol=tol.rtol)

    def test_fp8_attention_descale_is_applied(self, device):
        """A descale of s on V scales the output by s, and q_descale is not ignored."""
        batch, heads, seq_len, head_dim = 1, 2, 128, 64
        torch.manual_seed(0)
        shape = SdpaShape(batch, heads, seq_len, head_dim)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        one = self._descale(batch, heads, device)

        with torch.no_grad():
            base = self._fp8_sdpa(query, key, value, one, one, one)
            scaled_v = self._fp8_sdpa(query, key, value, one, one, one * 2)
            scaled_q = self._fp8_sdpa(query, key, value, one * 0.1, one, one)

        self.assertEqual(scaled_v.float(), base.float() * 2, atol=0.3, rtol=0.05)
        self.assertNotEqual(scaled_q.float(), base.float())

    def test_fp8_attention_backward_warns(self, device):
        batch, heads, seq_len, head_dim = 2, 4, 256, 64
        torch.manual_seed(0)
        shape = SdpaShape(batch, heads, seq_len, head_dim)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        query.requires_grad_(True)
        descale = self._descale(batch, heads, device)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._fp8_sdpa(query, key, value, descale, descale, descale)

        self.assertTrue(
            any("backward" in str(w.message).lower() for w in caught),
            msg="Expected a warning that the FP8 backward pass is unsupported",
        )

    def test_fp8_attention_compiles(self, device):
        batch, heads, seq_len, head_dim = 2, 8, 512, 64
        torch.manual_seed(0)
        shape = SdpaShape(batch, heads, seq_len, head_dim)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        descale = self._descale(batch, heads, device)

        with torch.no_grad():
            eager = self._fp8_sdpa(query, key, value, descale, descale, descale)
            compiled_fn = torch.compile(self._fp8_sdpa, fullgraph=True)
            compiled = compiled_fn(query, key, value, descale, descale, descale)

        self.assertEqual(eager.stride(), compiled.stride())
        self.assertEqual(eager, compiled, atol=0, rtol=0)

    def test_fp8_attention_causal_unsupported(self, device):
        torch.manual_seed(0)
        shape = SdpaShape(1, 2, 128, 64)
        query, key, value = (self._fp8(shape, device) for _ in range(3))
        one = self._descale(shape.batch, shape.num_heads, device)

        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "is_causal"):
            self._fp8_sdpa(query, key, value, one, one, one, is_causal=True)

    @parametrize("num_heads_q,num_heads_kv", [(8, 4), (8, 2), (8, 1), (16, 4)])
    @parametrize("compile", [False, True])
    def test_fp8_attention_gqa(self, device, num_heads_q, num_heads_kv, compile):
        """GQA/MQA with a different descale per batch and kv head, compared against
        MATH on the dequantized inputs. q_descale is indexed by kv head and shared
        by the query heads of the same group.
        """
        tol = Tolerances(0.25, 0.25)
        batch, seq_len, head_dim = 2, 512, 64
        group_size = num_heads_q // num_heads_kv
        torch.manual_seed(0)
        shape = SdpaShape(batch, num_heads_q, seq_len, head_dim)
        kv_shape = SdpaShape(batch, num_heads_kv, seq_len, head_dim)
        query = self._fp8(shape, device)
        key, value = (self._fp8(kv_shape, device) for _ in range(2))
        q_descale, k_descale, v_descale = (
            torch.empty(batch, num_heads_kv, device=device).uniform_(0.5, 1.5)
            for _ in range(3)
        )
        fp8_sdpa = self._fp8_sdpa
        if compile:
            fp8_sdpa = torch.compile(fp8_sdpa, fullgraph=True)

        def dequantize(x, descale):
            return x.float() * descale[:, :, None, None]

        with torch.no_grad():
            actual = fp8_sdpa(query, key, value, q_descale, k_descale, v_descale)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                expected = F.scaled_dot_product_attention(
                    dequantize(query, q_descale.repeat_interleave(group_size, dim=1)),
                    dequantize(key, k_descale).repeat_interleave(group_size, dim=1),
                    dequantize(value, v_descale).repeat_interleave(group_size, dim=1),
                )

        self.assertEqual(actual.shape, torch.Size(shape))
        self.assertEqual(actual.dtype, torch.bfloat16)  # FP8 inputs produce bfloat16
        self.assertEqual(actual.float(), expected, atol=tol.atol, rtol=tol.rtol)

    def test_fp8_attention_gqa_indivisible_heads(self, device):
        query = self._fp8(SdpaShape(1, 3, 128, 64), device)
        key = value = self._fp8(SdpaShape(1, 2, 128, 64), device)
        one = self._descale(1, 2, device)

        with self.assertRaisesRegex(RuntimeError, "must divide"):
            self._fp8_sdpa(query, key, value, one, one, one)


instantiate_device_type_tests(
    TestSDPAXpuOnly, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestFP8SDPAXpuOnly, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
