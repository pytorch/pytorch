# Owner(s): ["module: sdpa"]

import contextlib
from functools import cache, partial
from collections import namedtuple
import os
import pickle
import subprocess
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.nn.functional import scaled_dot_product_attention
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.attention.bias import CausalVariant, causal_lower_right, causal_upper_left
from torch.nn.parameter import Parameter
import unittest
from unittest.mock import patch, MagicMock, ANY
import math
import struct
import itertools
import torch.optim as optim
from torch.backends.cuda import can_use_flash_attention, SDPAParams
from torch.testing._internal.common_device_type import (
    expectedFailureMPS,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyAccelerator,
    onlyCUDA,
    onlyOn,
    skipCUDAIf,
    skipXPUIf,
)
import torch.utils.cpp_extension
from torch.testing._internal.common_nn import NNTestCase
from torch.testing._internal.common_utils import (
    TEST_WITH_ROCM,
    DeterministicGuard,
    isRocmArchAnyOf,
    MI350_ARCH,
    NAVI4_ARCH,
    skipIfCppFakeTensor,
    skipIfRocm,
    skipIfTorchDynamo,
    run_tests,
    decorateIf,
    parametrize,
    freeze_rng_state,
    TEST_WITH_CROSSREF,
    slowTest,
    set_default_dtype,
    gradcheck,
    make_tensor,
    NOTEST_CPU,
    TEST_WITH_TORCHDYNAMO,
    TEST_XPU,
    xfailIfNoAcceleratorTriton,
    xfailIf,
    setSdpaBackendsToDefaultFinally,
    skipIfXpu,
    skipIfMPS,
    HardwareClassification,
)
from torch._dynamo.testing import CompileCounterWithBackend


from torch.testing._internal.common_methods_invocations import wrapper_set_seed
from torch.testing._internal.common_cuda import (
    IS_JETSON,
    SM80OrLater,
    GFX12OrLater,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
    PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
    PLATFORM_SUPPORTS_FUSED_ATTENTION,
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    PLATFORM_SUPPORTS_CK_SDPA,
    PLATFORM_FUSED_ATTENTION_SUPPORTS_HDIM512,
    PLATFORM_SUPPORTS_BF16,
    tf32_off,
    tf32_on_and_off,
    tf32_enabled,
)
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU

SdpaShape = namedtuple('Sdpa_Shape', ['batch', 'num_heads', 'seq_len', 'head_dim'])
Tolerances = namedtuple('Tolerances', ['atol', 'rtol'])


@contextlib.contextmanager
def use_deterministic_algorithims(mode: bool, warn_only: bool):
    r"""
    This context manager can be used to temporarily enable or disable deterministic algorithms.
    Upon exiting the context manager, the previous state of the flag will be restored.
    """
    previous_mode: bool = torch.are_deterministic_algorithms_enabled()
    previous_warn_only: bool = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(mode, warn_only=warn_only)
        yield {}
    finally:
        torch.use_deterministic_algorithms(previous_mode, warn_only=previous_warn_only)


# Found in torch/testing/_comparison.py
default_atol = {torch.float16: 1e-3, torch.bfloat16: 1e-3, torch.float32: 1e-5}
default_rtol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1.3e-6}
# Smallest batch size/num_heads past the grid.y/z limit: 65535 on CUDA, 65536 on ROCm gfx12+.
LARGE_GRID_SIZE = 2**16 + (1 if TEST_WITH_ROCM else 0)

isSM8XDevice = torch.cuda.is_available() and torch.cuda.get_device_capability() in [(8, 6), (8, 7), (8, 9)]
isSM90Device = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
isSM120Device = torch.cuda.is_available() and torch.cuda.get_device_capability() in [(12, 0), (12, 1)]
isSM5xDevice = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 5
isLessThanSM80Device = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8


@cache
def _device_memory_capacity(device):
    return torch.accelerator.get_memory_info(device)[1]


def _cudnn_supports_d256_attention():
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        return False
    cudnn_version = torch.backends.cudnn.version() or 0
    device_capability = torch.cuda.get_device_capability()
    is_unsupported_sm107 = device_capability == (10, 7) and cudnn_version <= 92500
    supports_d256 = (
        device_capability == (9, 0) or device_capability[0] == 10
    ) and not is_unsupported_sm107
    return supports_d256 and cudnn_version > 92200


def _cudnn_d256_mixed_head_dim_bprop_unsupported():
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        return False
    return _cudnn_supports_d256_attention()


def _cudnn_supports_d192_attention():
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        return False
    cudnn_version = torch.backends.cudnn.version() or 0
    device_capability = torch.cuda.get_device_capability()
    is_sm90_or_sm10x = device_capability == (9, 0) or device_capability[0] == 10
    return is_sm90_or_sm10x and cudnn_version >= 91100


def _cudnn_supports_deterministic_attention_backward(device, layout):
    if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
        return False
    major = torch.cuda.get_device_capability(device)[0]
    cudnn_version = torch.backends.cudnn.version() or 0
    # Keep in sync with check_deterministic_sdpa_backward in MHA.cpp:
    # deterministic backward needs cuDNN 9.18.0+ on SM10x, and ragged inputs
    # are unsupported on SM8x and SM12x from cuDNN 9.18.1 on.
    if major == 10 and cudnn_version < 91800:
        return False
    if layout == "nested" and major in (8, 12) and cudnn_version >= 91801:
        return False
    return True


def _check_equal(
    golden: torch.Tensor,
    reference: torch.Tensor,
    test: torch.Tensor,
    fudge_factor: float,
    tensor_name: str | None = None
) -> None:
    """
    Compare test tensor against golden and reference tensors.
    Golden is the highest precision possible serving as the "ground truth"
    Reference is the same precision as test and should also serve as less precisie ground truth.
    We calcculate the "reference error" by comparing the golden to reference and use this as the
    measruing stick for the test tensor.

    Raises ValueError if compiled error exceeds threshold.

    Args:
        golden (torch.Tensor): The golden tensor to compare against.
        reference (torch.Tensor): The reference tensor for error calculation.
        test (torch.Tensor): The test tensor to be evaluated.
        fudge_factor (float): A multiplier for the reference error to determine the threshold.
        tensor_name (Optional[str], optional): Name of the tensor for error reporting. Defaults to None.

    Raises:
        ValueError: If the test tensor contains NaN values while the reference does not,
                    or if the test error exceeds the calculated threshold.

    Notes:
        - For nested tensors, the function recursively calls itself on each nested element.
        - The error threshold is calculated as the maximum of a default tolerance for float32
          and the product of the reference error and the fudge_factor.
        - If the test error exceeds the threshold, a ValueError is raised with a detailed message.
    """
    if golden.is_nested and reference.is_nested and test.is_nested:
        for gold, ref, tst in zip(golden.unbind(), reference.unbind(), test.unbind()):
            _check_equal(gold, ref, tst, fudge_factor, tensor_name)
        return

    # Compute error between golden
    test_error = (golden - test).abs().max()
    ref_error = (golden - reference).abs().max()

    if torch.isnan(test_error).any() and not torch.isnan(ref_error).any():
        raise ValueError("Output/Grad with NaN")

    # Calculate the error threshold as the maximum of:
    # 1. A predefined default tolerance for float32
    # 2. The reference error multiplied by the fudge factor
    threshold = max(default_atol[torch.float32], ref_error * fudge_factor)
    if test_error > threshold:
        name = tensor_name or ""
        msg = f"{name} Test error {test_error} is greater than threshold {threshold}!"
        raise ValueError(msg)


def _check_out_and_grad_legacy(
    out_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_query_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_key_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_value_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_attn_mask_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fudge_factors: dict[str, float] | None = None
) -> None:
    """
    Check output and gradients of attention mechanism tensors.
    Compares compiled results against reference and low-precision reference tensors.

    Args:
        out_tuple: Tuple of (ref, lp_ref, compiled) for output tensor
        grad_query_tuple: Tuple of (ref, lp_ref, compiled) for query gradient
        grad_key_tuple: Tuple of (ref, lp_ref, compiled) for key gradient
        grad_value_tuple: Tuple of (ref, lp_ref, compiled) for value gradient
        grad_attn_mask_tuple: Optional tuple of (ref, lp_ref, compiled) for attention mask gradient
        fudge_factors: Dictionary of fudge factors for each tensor type (default uses 5.0 for all)
    """
    default_fudge_factor = 5.0
    if fudge_factors is None:
        fudge_factors = {}

    out_ref, out_lp_ref, out = out_tuple

    with torch.no_grad():
        _check_equal(out_ref, out_lp_ref, out, fudge_factors.get('out', default_fudge_factor), "out")

        grad_checks = [
            (grad_query_tuple, "grad_query"),
            (grad_key_tuple, "grad_key"),
            (grad_value_tuple, "grad_value")
        ]

        for grad_tuple, name in grad_checks:
            ref_grad, lp_ref_grad, comp_grad = grad_tuple
            _check_equal(ref_grad, lp_ref_grad, comp_grad, fudge_factors.get(name, default_fudge_factor), name)

        if grad_attn_mask_tuple:
            attn_mask_ref_grad, attn_mask_ref_lp_grad, attn_mask_grad = grad_attn_mask_tuple
            _check_equal(
                attn_mask_ref_grad,
                attn_mask_ref_lp_grad,
                attn_mask_grad,
                fudge_factors.get("grad_attn_mask", default_fudge_factor),
                "grad_attn_mask",
            )


def check_out_and_grad(
    out_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_query_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_key_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_value_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_attn_mask_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fudge_factors: dict[str, float] | None = None,
) -> None:
    arguments = (out_tuple, grad_query_tuple, grad_key_tuple, grad_value_tuple, grad_attn_mask_tuple, fudge_factors)
    if fudge_factors is not None and type(fudge_factors) is not dict:
        return _check_out_and_grad_legacy(*arguments)
    factors = {} if fudge_factors is None else fudge_factors
    checks = [(out_tuple, "out"), (grad_query_tuple, "grad_query"), (grad_key_tuple, "grad_key"), (grad_value_tuple, "grad_value")]
    if grad_attn_mask_tuple:
        checks.append((grad_attn_mask_tuple, "grad_attn_mask"))
    if any(type(values) not in (tuple, list) or len(values) != 3 for values, _ in checks):
        return _check_out_and_grad_legacy(*arguments)
    golden = out_tuple[0]
    if type(golden) is not torch.Tensor or golden.dtype not in (torch.float32, torch.float64):
        return _check_out_and_grad_legacy(*arguments)
    allowed = (torch.float16, torch.bfloat16, torch.float32) + ((torch.float64,) if golden.dtype == torch.float64 else ())
    for values, name in checks:
        gold, ref, test = values
        factor = factors.get(name, 5.0)
        if (type(factor) not in (int, float) or (type(factor) is int and not -(2**63) <= factor < 2**63)
                or any(type(tensor) is not torch.Tensor or tensor.is_nested or tensor.layout != torch.strided
                       or not tensor.is_cuda or tensor.device != golden.device or tensor.shape != gold.shape
                       or not tensor.numel() or tensor.dtype not in allowed for tensor in values)
                or gold.dtype != golden.dtype):
            return _check_out_and_grad_legacy(*arguments)
    with torch.no_grad():
        errors = []
        for (gold, ref, test), name in checks:
            test_error = (gold - test).abs().max()
            ref_error = (gold - ref).abs().max()
            errors.extend((test_error, ref_error, ref_error * factors.get(name, 5.0)))
        host = torch.stack(errors).cpu().tolist()
        atol = default_atol[torch.float32]
        if golden.dtype == torch.float32:
            # Match the scalar promotion in the original CUDA comparison.
            atol = struct.unpack("f", struct.pack("f", atol))[0]
        for index, (values, name) in enumerate(checks):
            test_error, ref_error, scaled_ref_error = host[3 * index:3 * index + 3]
            if (math.isnan(test_error) and not math.isnan(ref_error)) or test_error > max(atol, scaled_ref_error):
                _check_equal(*values, factors.get(name, 5.0), name)


def query_key_value_clones(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, dtype: torch.dtype = None):
    """ Clones the query, key, and value tensors and moves them to the specified dtype. """
    if dtype is None:
        dtype = query.dtype
    query_ref = query.detach().to(dtype=dtype, copy=True).requires_grad_(query.requires_grad)
    key_ref = key.detach().to(dtype=dtype, copy=True).requires_grad_(key.requires_grad)
    value_ref = value.detach().to(dtype=dtype, copy=True).requires_grad_(value.requires_grad)
    return query_ref, key_ref, value_ref

def _is_rocm_ck_fa():
    return TEST_WITH_ROCM and torch.backends.cuda.preferred_rocm_fa_library() == torch._C._ROCmFABackend.Ck

def _ck_dropout_keep_mask(randval, p):
    # CK reports the random byte it drew for each element and keeps the element when that byte is
    # <= int((1 - p) * 255).
    return randval <= int((1.0 - p) * 255.0)

def _get_mem_eff_drop_mask(batch_size, n_heads, q_len, kv_len, p, seed, offset, device, head_dim, dtype):
    if _is_rocm_ck_fa():
        # CK mem-efficient attention runs the CK flash forward, so the flash debug mask (CK's random
        # bytes) generated from the same seed/offset and shapes is the dropout mask mem-efficient
        # attention applied. CK has no fp32 kernels, so fp32 callers get the fp16 mask.
        mask_dtype = torch.float16 if dtype == torch.float32 else dtype
        q = torch.zeros(batch_size, n_heads, q_len, head_dim, device=device, dtype=mask_dtype)
        k = torch.zeros(batch_size, n_heads, kv_len, head_dim, device=device, dtype=mask_dtype)
        gen = torch.cuda.default_generators[q.device.index]
        with torch.random.fork_rng(devices=[q.device]):
            gen.manual_seed(seed)
            gen.set_offset(offset)
            dbug_mask = torch.ops.aten._scaled_dot_product_flash_attention(q, k, k, p, return_debug_mask=True)[-1]
        return _ck_dropout_keep_mask(dbug_mask, p).to(torch.float32)
    mask = torch.empty((batch_size, n_heads, q_len, kv_len), device=device, dtype=torch.float32)
    rand_uniform = torch._fill_mem_eff_dropout_mask_(mask, p, seed, offset)
    # On ROCM _fill_mem_eff_dropout_mask fills 0.5 if (prng > p) otherwise -0.5 to the tensor
    tester_p = p if not TEST_WITH_ROCM else 0.0
    return (rand_uniform > tester_p).to(torch.float32)

def get_platform_specific_sdpa():
    ret = []
    if PLATFORM_SUPPORTS_FLASH_ATTENTION:
        ret.append(SDPBackend.FLASH_ATTENTION)
    if PLATFORM_SUPPORTS_MEM_EFF_ATTENTION:
        ret.append(SDPBackend.EFFICIENT_ATTENTION)
    if PLATFORM_SUPPORTS_CUDNN_ATTENTION:
        ret.append(SDPBackend.CUDNN_ATTENTION)
    if not ret:
        # Add a placeholder, an empty list causes "An empty arg_values was passed to @parametrize"
        ret.append(SDPBackend.EFFICIENT_ATTENTION)
    return ret

PLATFORM_SPECIFIC_SDPA = get_platform_specific_sdpa()
# Indicate the Efficient attention backend can support:
# 1. sequence longher than 512
# 2. head dimsion larger than 64
MEM_EFF_CAPABILITY_MATCHES_SM80 = SM80OrLater or TEST_WITH_ROCM

def rand_sdpa_tensor(shape: SdpaShape, device: str, dtype: torch.dtype, type: str,
                     requires_grad: bool = False, packed: bool = False) -> torch.Tensor:
    """Creates rand dense or nested tensor with given shape and type.

    Args:
        shape (Tuple[int]): Shape of Tensor to construct
        device (str): which device to create tensor on
        dtype (torch.dtype): Tensors' dtype
        type (str): Nested or Dense
        requires_grad (bool, optional): Tensors grad status. Defaults to False.
        packed (bool, optional): Whether to create a single QKV packed or not. Defaults to False.

    Returns:
        torch.Tensor: A new tensor
    """
    batch, num_heads, seq_len, head_dim = shape.batch, shape.num_heads, shape.seq_len, shape.head_dim
    if type == "nested":
        if isinstance(seq_len, list):
            def _size(i):
                return (seq_len[i], num_heads, head_dim) if not packed else (seq_len[i], 3 * num_heads * head_dim)

            return torch.nested.nested_tensor([
                torch.randn(_size(i), device=device, dtype=dtype, requires_grad=requires_grad)
                for i in range(batch)])
        else:
            size = (seq_len, num_heads, head_dim) if not packed else (seq_len, 3 * num_heads * head_dim)
            return torch.nested.nested_tensor([
                torch.randn(size, device=device, dtype=dtype, requires_grad=requires_grad)
                for _ in range(batch)])
    else:
        if not isinstance(seq_len, int):
            raise AssertionError(f"seq_len should be int, got {type(seq_len)}")
        size = (batch, seq_len, num_heads, head_dim) if not packed else (batch, seq_len, 3 * num_heads * head_dim)
        return torch.randn(size, device=device, dtype=dtype, requires_grad=requires_grad)


def make_strided_sdpa_input(
    shape: tuple[int, int, int, int],
    layout: str,
    device: str,
    dtype: torch.dtype,
    requires_grad: bool = True,
) -> torch.Tensor:
    """Create a leaf SDPA input with last-dimension stride one."""
    batch, num_heads, seq_len, head_dim = shape
    match layout:
        case "padded":
            tensor = torch.randn(
                batch, num_heads, seq_len, head_dim + 8, device=device, dtype=dtype
            )[..., :head_dim]
        case "offset":
            tensor = torch.randn(
                batch, num_heads, seq_len, head_dim + 16, device=device, dtype=dtype
            )[..., 8 : head_dim + 8]
        case "sequence_sliced":
            tensor = torch.randn(
                batch, num_heads, seq_len * 2, head_dim, device=device, dtype=dtype
            )[:, :, ::2]
        case "head_sliced":
            tensor = torch.randn(
                batch, num_heads * 2, seq_len, head_dim, device=device, dtype=dtype
            )[:, ::2]
        case "transposed":
            tensor = torch.randn(
                num_heads, batch, seq_len, head_dim, device=device, dtype=dtype
            ).transpose(0, 1)
        case "batch_expanded":
            tensor = torch.randn(
                1, num_heads, seq_len, head_dim, device=device, dtype=dtype
            ).expand(batch, -1, -1, -1)
        case _:
            raise AssertionError(f"Unknown layout: {layout}")
    return tensor.detach().requires_grad_(requires_grad)


class TestTransformersGeneric(NNTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_sdp_backend_pickle(self):
        for backend in SDPBackend.__members__.values():
            self.assertEqual(pickle.loads(pickle.dumps(backend)), backend)

    @unittest.skipIf(sys.version_info < (3, 11), "not supported on pre-3.11 Python")
    def test_encoder_padding_and_src_mask_bool(self):
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=32,
            dropout=0.1,
            activation='relu',
            batch_first=True,
        )
        encoder_norm = nn.LayerNorm(16)
        encoder = nn.TransformerEncoder(
            encoder_layer, 2, encoder_norm
        )

        inputs = torch.randn(2, 3, 16)

        src_mask = torch.ones(3, 3, dtype=torch.bool).triu_(diagonal=1)
        input_seq_len = torch.tensor([3, 2])
        padding_mask = (
            torch.arange(3)[None, :].cpu() >= input_seq_len[:, None]
        )

        with (self.assertNoLogs(None) if not TEST_WITH_TORCHDYNAMO else contextlib.nullcontext()):
            encoder(
                inputs,
                mask=src_mask,
                src_key_padding_mask=padding_mask,
            )

    @skipIfTorchDynamo(msg="https://github.com/pytorch/pytorch/issues/101787")
    @unittest.skipIf(sys.version_info < (3, 11), "not supported on pre-3.11 Python")
    def test_decoder_padding_and_src_mask_bool(self):

        def transformer_decoder(inputs, input_seq_len, memory):
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=16,
                nhead=2,
                dim_feedforward=32,
                dropout=0.1,
                activation='relu',
                batch_first=True,
            )
            decoder_norm = nn.LayerNorm(16)
            decoder = nn.TransformerDecoder(
                decoder_layer, 2, decoder_norm
            )

            src_mask = torch.ones(
                inputs.shape[1], inputs.shape[1], dtype=torch.bool
            ).triu_(diagonal=1)
            padding_mask = (
                torch.arange(inputs.shape[1])[None, :].cpu()
                >= input_seq_len[:, None]
            )

            return decoder(
                inputs,
                memory,
                tgt_mask=src_mask,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
            )

        inputs = torch.randn(2, 3, 16)
        memory = torch.randn(2, 3, 16)
        input_seq_len = torch.tensor([3, 2])

        with self.assertNoLogs(None):
            transformer_decoder(inputs, input_seq_len, memory)

    def test_encoder_is_causal(self):

        d_model = 3
        layer = torch.nn.TransformerEncoderLayer(d_model, 1, 6, batch_first=True)
        layer.eval()
        x = torch.randn(1, 5, d_model)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(x.size(1))
        is_causal_output = layer(x, src_mask=mask, is_causal=True)
        masked_output = layer(x, src_mask=mask)

        self.assertEqual(masked_output, is_causal_output)

    @unittest.skipIf(TEST_WITH_CROSSREF, 'Fastpath not available with crossref')
    @torch.no_grad()
    def test_mask_check_fastpath(self):
        """
        Test that fastpath is executed independently of the masks that are passed.
        If the passed key padding mask is left aligned or mask_check=False, test that nested tensors are used
        (sparsity fastpath), otherwise use fastpath with traditional tensors.
        Also test that fast path is executed with both key padding mask and attention mask passed at the same time.
        """

        x = torch.Tensor([[[1, 2], [3, 4], [5, 6]]]).to(torch.float)

        def _test_fastpath(model, key_padding_mask, mock_return_value, attn_mask=None, nested_tensors=True):
            with patch('torch._transformer_encoder_layer_fwd') as fastpath_mock:
                fastpath_mock.return_value = mock_return_value
                model(x, src_key_padding_mask=key_padding_mask, mask=attn_mask)

                # If mock was called, fastpath was taken
                self.assertTrue(fastpath_mock.called)

                # If mock was called with nested tensors, sparsity fastpath was taken
                for call_args, _ in fastpath_mock.call_args_list:
                    self.assertEqual(call_args[0].is_nested, nested_tensors)

        @skipIfCppFakeTensor("no nested tensor support")
        def _test_nested_fastpath(model, key_padding_mask):
            nt = torch.nested.nested_tensor([torch.ones((2, 2), dtype=torch.float)])
            _test_fastpath(model, key_padding_mask, nt, nested_tensors=True)

        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=2, nhead=2, dim_feedforward=8, batch_first=True)

        model = torch.nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=True, mask_check=True)
        model.eval()

        aligned_key_padding_mask = torch.Tensor([[0, 0, 1]]).to(torch.bool)
        not_aligned_key_padding_mask = torch.Tensor([[1, 0, 1]]).to(torch.bool)
        attn_mask = torch.Tensor([[1, 0, 1], [0, 1, 0], [1, 0, 1]]).to(torch.bool)
        tensor_return_value = torch.ones((1, 3, 2), dtype=torch.float)

        # Left aligned mask results in sparsity fastpath
        with self.subTest(nested_tensor=True, mask_check=True):
            _test_nested_fastpath(model, aligned_key_padding_mask)

        # Not aligned mask results in fastpath
        _test_fastpath(model, not_aligned_key_padding_mask, tensor_return_value, nested_tensors=False)

        model = torch.nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False, mask_check=True)
        model.eval()

        # If nested tensor disabled, fastpath is always taken
        _test_fastpath(model, aligned_key_padding_mask, tensor_return_value, nested_tensors=False)
        _test_fastpath(model, not_aligned_key_padding_mask, tensor_return_value, nested_tensors=False)
        # Fast path is taken if both attention mask and key padding mask are present
        _test_fastpath(model, aligned_key_padding_mask, tensor_return_value, attn_mask=attn_mask, nested_tensors=False)

        model = torch.nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=True, mask_check=False)
        model.eval()

        # Mask check disabled results in sparisty fastpath, independently of the mask
        with self.subTest(nested_tensor=True, mask_check=False):
            _test_nested_fastpath(model, aligned_key_padding_mask)
            _test_nested_fastpath(model, not_aligned_key_padding_mask)

    # Test failing MHA when bias was NoneType
    def test_bias_is_none(self):
        x = torch.rand((1, 5, 10))
        model = torch.nn.modules.activation.MultiheadAttention(10, 1, bias=False, batch_first=True)
        model.eval()
        model(x, x, x)
        # completes without error


class TestTransformersAccelerator(NNTestCase):
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("dtype", [torch.float32, torch.float16])
    @parametrize("norm_first", [False, True])
    @parametrize("activation", ["relu", "gelu"])
    @torch.inference_mode()
    def test_decoder_only_layer(self, device, dtype, norm_first, activation):
        # Encoder layers with causal self-attention form a decoder-only stack without cross-attention.
        layer = nn.TransformerEncoderLayer(
            d_model=16, nhead=4, dim_feedforward=32, dropout=0.0,
            activation=activation, batch_first=True, norm_first=norm_first,
            device=device, dtype=dtype,
        )
        decoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False).eval()
        embedding = nn.Embedding(32, 16, device=device, dtype=dtype)
        tokens = torch.arange(10, device=device).reshape(2, 5)
        inputs = embedding(tokens)
        causal_mask = torch.ones((5, 5), device=device, dtype=torch.bool).triu(1)
        full = decoder(inputs, mask=causal_mask, is_causal=True)
        self.assertEqual(full.shape, inputs.shape)
        self.assertTrue(torch.isfinite(full).all())
        atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (1e-5, 1e-5)
        for length in range(1, tokens.size(1) + 1):
            prefix = decoder(inputs[:, :length], mask=causal_mask[:length, :length], is_causal=True)
            self.assertEqual(prefix, full[:, :length], atol=atol, rtol=rtol)
        changed_tokens = tokens.clone()
        changed_tokens[:, 2:] += 10
        changed = decoder(embedding(changed_tokens), mask=causal_mask, is_causal=True)
        self.assertEqual(changed[:, :2], full[:, :2], atol=atol, rtol=rtol)
        changed_past = tokens.clone()
        changed_past[:, 0] += 10
        past_result = decoder(embedding(changed_past), mask=causal_mask, is_causal=True)
        self.assertNotEqual(past_result[:, 1:], full[:, 1:], atol=atol, rtol=rtol)
        self.assertNotEqual(decoder(inputs)[:, :2], full[:, :2], atol=atol, rtol=rtol)

    @slowTest
    def test_train_with_pad_and_catch_error(self, device):
        iters = 100
        pad_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool).to(device)
        layer = nn.TransformerEncoderLayer(
            d_model=2,
            dim_feedforward=4,
            nhead=2,
            batch_first=True,
            activation="gelu",
            dropout=0,
        )
        criterion = nn.MSELoss()
        encoder = nn.TransformerEncoder(layer, 2).to(device)
        optimizer = optim.SGD(encoder.parameters(), lr=0.1, momentum=0.9)
        encoder.train()
        for _ in range(iters):
            encoder.train()
            optimizer.zero_grad()
            inputs = torch.cat([torch.randn(1, 2, 2), torch.zeros(1, 2, 2)], dim=1).to(device)

            outputs = encoder(inputs, src_key_padding_mask=pad_mask)

            loss = criterion(outputs[:, 0:2, :], inputs[:, 0:2, :])
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                test = torch.cat([torch.randn(1, 2, 2), torch.zeros(1, 2, 2)], dim=1).to(device)

                # Expect uint8 type not supported
                e = None
                try:
                    encoder(test, src_key_padding_mask=pad_mask.to(torch.uint8))
                except AssertionError:
                    continue
                self.assertFalse(e, "Failed to catch unsupported uint8 type exception")

                test_train_bool = encoder(test, src_key_padding_mask=pad_mask)
                encoder.eval()

                # Expect long type not supported
                e = None
                try:
                    encoder(test, src_key_padding_mask=pad_mask.to(torch.int64))
                except AssertionError as e:
                    continue
                self.assertFalse(e, "Failed to catch unsupported Long type exception")

                test_eval_bool = encoder(test, src_key_padding_mask=pad_mask)
                l1_bool = nn.L1Loss()(test_train_bool[:, 0:2, :], test_eval_bool[:, 0:2, :]).item()
                self.assertTrue(l1_bool < 1e-4, "Eval/Train difference in pad_mask BOOL")

    @tf32_on_and_off(0.001)
    @parametrize("attn_mask_dim", [2, 3, None])
    @parametrize("key_padding_mask_dim", [2, None])
    @parametrize("mask_dtype", [torch.bool, torch.float32])
    def test_multiheadattention_fastpath_attn_mask(self, device, attn_mask_dim, key_padding_mask_dim, mask_dtype):
        # MHA converts all
        with torch.no_grad():
            B = 2
            L = 4
            D = 8
            H = 4

            if attn_mask_dim == 2:
                attn_mask = make_tensor((L, L), dtype=mask_dtype, device=device)
            elif attn_mask_dim == 3:
                attn_mask = make_tensor((B, 1, L, L), dtype=mask_dtype, device=device).expand(B, H, L, L).reshape(B * H, L, L)
            elif attn_mask_dim is None:
                attn_mask = None

            if key_padding_mask_dim == 2:
                key_padding_mask = make_tensor((B, L), dtype=mask_dtype, device=device)
            elif key_padding_mask_dim is None:
                key_padding_mask = None

            mha = nn.MultiheadAttention(D, H, batch_first=True, device=device)
            X = torch.randn(B, L, D, device=device)

            mha.train()  # disable fast path
            out, _ = mha(X, X, X, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
            mha.eval()  # enable fast path
            out_fp, _ = mha(X, X, X, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
            # The FP kernel will return NaNs while the sdpa kernel which is ran when the fast path is turned off returns 0 instead
            # of NaNs for fully masked rows
            self.assertEqual(out, out_fp.nan_to_num())

    @onlyAccelerator
    def test_multiheadattention_fastpath_fp16_head_dim_alignment(self, device):
        previous_fastpath = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.manual_seed(0)
            mha = nn.MultiheadAttention(
                96,
                16,
                dropout=0.2,
                batch_first=True,
                dtype=torch.float16,
                device=device,
            )
            x = torch.randn(8, 32, 96, device=device, dtype=torch.float16) * 238.15560380049612
            uses_fused_sdpa = True
            if torch.device(device).type == "xpu":
                uses_fused_sdpa = mha.head_dim % 8 == 0
            elif torch.device(device).type == "cuda":
                q = x.view(x.size(0), -1, mha.num_heads, mha.head_dim).transpose(1, 2)
                fused = (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION)
                uses_fused_sdpa = torch._fused_sdp_choice(q, q, q) in [b.value for b in fused]
            with torch.no_grad():
                torch.backends.mha.set_fastpath_enabled(True)
                mha.eval()
                out, _ = mha(x, x, x, need_weights=False)
                torch.backends.mha.set_fastpath_enabled(False)
                out_ref, _ = mha(x, x, x, need_weights=False)
            if not uses_fused_sdpa:
                # When no fused SDPA backend is selected for these inputs the fast path
                # falls back to fp16 bmm/softmax, whose scores overflow:
                # https://github.com/pytorch/pytorch/issues/204062
                self.assertTrue(torch.isfinite(out_ref).all())
                msg = "fast path is finite now; #204062 may be fixed, remove this branch"
                self.assertFalse(torch.isfinite(out).all(), msg=msg)
                return
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(out, out_ref, atol=2e-2, rtol=8e-2)
        finally:
            torch.backends.mha.set_fastpath_enabled(previous_fastpath)

    @parametrize("nhead", [1, 4, 8])
    def test_transformerencoderlayer_src_mask(self, device, nhead):
        batch_size = 2
        seqlen = 4
        d_model = 8
        dim_feedforward = 32

        model = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True).to(device)
        src = torch.rand(batch_size, seqlen, d_model).to(device)  # bs, seqlen, d_model
        src_mask = torch.zeros(seqlen, seqlen).to(torch.bool).to(device)

        model(src, src_mask=src_mask)
        model.eval()
        with torch.no_grad():
            model(src, src_mask=src_mask)

    @parametrize("nhead", [3, 4])
    def test_transformerencoderlayer_no_fastpath_with_hooks(self, device, nhead):
        batch_size = 2
        seqlen = 4
        d_model = 12

        model = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model,
            batch_first=True).to(device).eval()
        src = torch.rand(batch_size, seqlen, d_model).to(device)  # bs, seqlen, d_model

        cache = []

        # forward hook to save output
        def hook(module, inputs, output):
            cache.append(output[0].detach())

        # register hook to get the output of the self-attention layer
        handle = model.self_attn.register_forward_hook(hook)

        # forward pass
        with torch.inference_mode():
            model(src)

        # output of the self-attention layer
        if len(cache) != 1:
            raise AssertionError(f"Expected 1 output, got {len(cache)}")

        # remove hook
        handle.remove()

    # Test asserts fastpath == slowpath, both running under the current
    # precision — so the @tf32_on_and_off tolerance applies to the mutual
    # agreement of two TF32-rounded outputs, not to TF32-vs-FP32. Measured
    # worst case on MI300 at d_model=12/seqlen<=1040 is ~1e-3, well under
    # 0.002. For d_model=256 the inner GEMMs have K=256 (vs K=12), so
    # summation-order drift between the two paths under hipBLASLt FAST_TF32
    # scales ~sqrt(256/12) ≈ 4.6x and compounds through 2 encoder layers;
    # use a looser tolerance on ROCm to cover that worst case while keeping
    # CUDA strict. See https://github.com/jeffdaily/tf32_analysis.
    @tf32_on_and_off(0.02 if TEST_WITH_ROCM else 0.002)
    @parametrize("enable_nested_tensor", [True, False])
    @parametrize("use_autocast", [True, False])
    @parametrize("d_model", [12, 256])
    def test_transformerencoder_fastpath(self, device, enable_nested_tensor, use_autocast, d_model):
        """
        Test TransformerEncoder fastpath output matches slowpath output
        """
        torch.manual_seed(1234)
        nhead = 4
        dim_feedforward = d_model
        batch_first = True

        model = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=batch_first),
            num_layers=2,
            enable_nested_tensor=enable_nested_tensor
        ).to(device).eval()

        # each input is (input, mask)
        input_mask_pairs = [
            (
                torch.rand(3, 2, d_model),
                [
                    [0, 1],
                    [0, 1],
                    [1, 1]
                ]
            ),
            (
                torch.rand(2, 100, d_model),
                [
                    [0] * 98 + [1] * 2,
                    [0] * 90 + [1] * 10
                ]
            ),
            # softmax.cu switches from fast->slowpath at masked seqlen 1024. test 1024.
            (
                torch.rand(2, 1024, d_model),
                [
                    [0] * 1020 + [1] * 4,
                    [0] * 1024,
                ]
            ),
            (
                torch.rand(1, 1026, d_model),
                [[0] * 1024 + [1] * 2]
            ),
            # softmax.cu switches from fast->slowpath at masked seqlen 1024. test range of masks above 1024.
            (
                torch.rand(4, 1040, d_model),
                [
                    [0] * 1024 + [1] * 16,
                    [0] * 1025 + [1] * 15,
                    [0] * 1031 + [1] * 9,
                    [0] * 1040,
                ]
            )
        ]
        input_mask_pairs = [
            (
                torch.tensor(pair[0], device=device, dtype=torch.get_default_dtype()),  # float input
                torch.tensor(pair[1], device=device, dtype=torch.bool)  # bool mask
            ) for pair in input_mask_pairs
        ]

        maybe_autocast = torch.autocast("cuda", dtype=torch.float16) if use_autocast else contextlib.nullcontext()
        with maybe_autocast:
            if (
                torch._dynamo.config.use_cpp_fake_tensor
                and enable_nested_tensor
                and not torch.is_autocast_enabled()
            ):
                self.skipTest("no nested tensor support")
            for input, src_key_padding_mask in input_mask_pairs:
                with torch.no_grad():
                    fastpath_output = model(input, src_key_padding_mask=src_key_padding_mask)
                slowpath_output = model(input, src_key_padding_mask=src_key_padding_mask)  # reference
                # Make sure fastpath_output is same shape as slowpath_output and mask.
                # When enable_nested_tensor=true, fastpath_output may be smaller than input tensor.
                # Eg if input bs=1, seqlen=6, and we mask out 2 tokens, fastpath_output will have bs=1, seqlen=4.
                # Expand back to old size to match.
                bs, true_seqlen, embed_dim = fastpath_output.shape
                expanded_seqlen = src_key_padding_mask.shape[1]
                fastpath_output_expanded = torch.zeros(bs, expanded_seqlen, embed_dim, device=device)
                fastpath_output_expanded[:, :true_seqlen, :] = fastpath_output
                # no garauntees on output corresponding to masked tokens, so they may vary between slow/fast path. set all to 0.
                fastpath_output_expanded = fastpath_output_expanded.masked_fill(src_key_padding_mask.unsqueeze(-1), 0)
                slowpath_output = slowpath_output.masked_fill(src_key_padding_mask.unsqueeze(-1), 0)
                self.assertEqual(fastpath_output_expanded, slowpath_output)

    @tf32_on_and_off(0.001)
    @parametrize("with_no_grad", [True, False])
    @parametrize("training", [True, False])
    @parametrize("enable_nested_tensor", [False])
    def test_transformerencoder_square_input(self, with_no_grad, training, enable_nested_tensor, device):
        """
        Test for edge cases when input of shape (batch size, sequence length, embedding dimension) has
        batch size == sequence length
        """
        model = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(d_model=4, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True),
            num_layers=2,
            enable_nested_tensor=enable_nested_tensor
        ).to(device)

        with torch.no_grad():
            # set constant weights of the model
            for p in model.parameters():
                x = p.data
                sz = x.view(-1).size(0)
                shape = x.shape
                x = torch.cos(torch.arange(0, sz).float().view(shape))
                p.data.copy_(x)

        if training:
            model = model.train()
        else:
            model = model.eval()
        x = torch.arange(0, 16).reshape(2, 2, 4).to(torch.get_default_dtype()).to(device)
        src_mask = torch.Tensor([[0, 1], [0, 0]]).to(torch.bool).to(device)

        if with_no_grad:
            cm = torch.no_grad()
        else:
            cm = contextlib.nullcontext()
        with cm:
            result = model(x, mask=src_mask)

        ref_output = torch.Tensor([[[2.420306205749512, 0.017629241570830, -0.607857942581177, -0.085519507527351],
                                    [2.420306205749512, 0.017629241570830, -0.607857942581177, -0.085519507527351]],
                                   [[2.419836044311523, 0.017548924311996, -0.608187675476074, -0.085347734391689],
                                    [2.419836044311523, 0.017548924311996, -0.608187675476074, -0.085347734391689]]]
                                  ).to(device)
        self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
        self.assertEqual(result, ref_output)

    @parametrize("batch_first", [True, False])
    @parametrize("training", [True, False])
    @parametrize("enable_nested_tensor", [True, False])
    def test_transformerencoder(self, batch_first, training, enable_nested_tensor, device):
        def get_a_test_layer(activation, batch_first=False):
            d_model = 4
            nhead = 2
            dim_feedforward = 16
            dropout = 0.0

            layer = nn.TransformerEncoderLayer(
                d_model,
                nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                batch_first=batch_first,
            ).to(device)

            with torch.no_grad():
                # set constant weights of the model
                for p in layer.parameters():
                    x = p.data
                    sz = x.view(-1).size(0)
                    shape = x.shape
                    x = torch.cos(torch.arange(0, sz).float().view(shape))
                    p.data.copy_(x)

            return layer

        # this is a deterministic test for TransformerEncoder
        activation = F.relu

        def _test(batch_first, training, enable_nested_tensor):
            def perm_fn(x):
                return x.transpose(1, 0) if batch_first else x

            encoder_layer = get_a_test_layer(activation=activation,
                                             batch_first=batch_first)

            model = nn.TransformerEncoder(
                encoder_layer, 1, enable_nested_tensor=enable_nested_tensor
            ).to(device)

            if not training:
                model = model.eval()

            # deterministic input
            encoder_input = perm_fn(torch.tensor([[[0.7462, 0.6653, 0.5679, 0.4891],
                                                   [0.5387, 0.1655, 0.3565, 0.0471]],
                                                  [[0.8335, 0.2799, 0.5031, 0.2947],
                                                   [0.1402, 0.0318, 0.7636, 0.1346]],
                                                  [[0.6333, 0.9344, 0.1376, 0.9938],
                                                   [0.8924, 0.2872, 0.6692, 0.2944]],
                                                  [[0.9897, 0.6915, 0.3154, 0.1733],
                                                   [0.8645, 0.3513, 0.3064, 0.0767]],
                                                  [[0.8117, 0.2366, 0.4838, 0.7881],
                                                   [0.3718, 0.4945, 0.9511, 0.0864]]]
                                                 )).to(device)
            result = model(encoder_input)
            ref_output = perm_fn(torch.tensor([[[2.428589, 0.020835, -0.602055, -0.085249],
                                                [2.427987, 0.021213, -0.602496, -0.084103]],
                                               [[2.424689, 0.019155, -0.604793, -0.085672],
                                                [2.413863, 0.022211, -0.612486, -0.072490]],
                                               [[2.433774, 0.021598, -0.598343, -0.087548],
                                                [2.425104, 0.019748, -0.604515, -0.084839]],
                                               [[2.436185, 0.022682, -0.596625, -0.087261],
                                                [2.433556, 0.021891, -0.598509, -0.086832]],
                                               [[2.416246, 0.017512, -0.610712, -0.082961],
                                                [2.422901, 0.024187, -0.606178, -0.074929]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            # all 0 src_mask
            src_mask = torch.zeros([5, 5]).to(device) == 1
            result = model(encoder_input, mask=src_mask)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            # all 0
            mask = torch.zeros([2, 5]).to(device) == 1
            with self.subTest(mask="all_false"):
                if (
                    torch._dynamo.config.use_cpp_fake_tensor
                    and enable_nested_tensor
                    and batch_first
                    and not training
                ):
                    self.skipTest("no nested tensor support")
                result = model(encoder_input, src_key_padding_mask=mask)
                self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
                torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            mask[0, 1] = 1
            mask[1, 3] = 1
            mask[1, 4] = 1
            result = model(encoder_input, src_key_padding_mask=mask)
            ref_output = perm_fn(torch.tensor([[[2.429026, 0.020793, -0.601741, -0.085642],
                                                [2.428811, 0.021445, -0.601912, -0.084252]],
                                               [[2.425009, 0.019155, -0.604566, -0.085899],
                                                [2.415408, 0.02249, -0.611415, -0.073]],
                                               [[2.434199, 0.021682, -0.598039, -0.087699],
                                                [2.42598, 0.019941, -0.603896, -0.085091]],
                                               [[2.436457, 0.022736, -0.59643, -0.08736],
                                                [2.434021, 0.022093, -0.598179, -0.08679]],
                                               [[2.416531, 0.017498, -0.610513, -0.083181],
                                                [2.4242, 0.024653, -0.605266, -0.074959]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            # test case 2, multiple layers no norm
            model = nn.TransformerEncoder(encoder_layer, 2, enable_nested_tensor=enable_nested_tensor).to(device)
            if not training:
                model = model.eval()
            result = model(encoder_input, src_key_padding_mask=mask)
            ref_output = perm_fn(torch.tensor([[[2.419051, 0.017446, -0.608738, -0.085003],
                                                [2.419102, 0.017452, -0.608703, -0.085026]],
                                               [[2.419043, 0.017445, -0.608744, -0.084999],
                                                [2.419052, 0.017446, -0.608738, -0.085004]],
                                               [[2.419067, 0.017448, -0.608727, -0.085010],
                                                [2.419098, 0.017452, -0.608706, -0.085024]],
                                               [[2.419072, 0.017449, -0.608724, -0.085012],
                                                [2.419119, 0.017455, -0.608691, -0.085034]],
                                               [[2.419019, 0.017442, -0.608761, -0.084989],
                                                [2.419075, 0.017449, -0.608722, -0.085014]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            model = nn.TransformerEncoder(encoder_layer, 6, enable_nested_tensor=enable_nested_tensor).to(device)
            if not training:
                model = model.eval()
            result = model(encoder_input, src_key_padding_mask=mask)
            ref_output = perm_fn(torch.tensor([[[2.419101, 0.017453, -0.608703, -0.085025],
                                                [2.419101, 0.017453, -0.608704, -0.085025]],
                                               [[2.419101, 0.017453, -0.608703, -0.085025],
                                                [2.419101, 0.017453, -0.608704, -0.085025]],
                                               [[2.419101, 0.017453, -0.608703, -0.085025],
                                                [2.419101, 0.017453, -0.608704, -0.085025]],
                                               [[2.419101, 0.017453, -0.608703, -0.085025],
                                                [2.419101, 0.017453, -0.608704, -0.085025]],
                                               [[2.419101, 0.017453, -0.608703, -0.085025],
                                                [2.419101, 0.017453, -0.608704, -0.085025]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            # test case 3, multiple layers with norm
            # d_model = 4
            norm = nn.LayerNorm(4)
            model = nn.TransformerEncoder(encoder_layer, 2, norm=norm,
                                          enable_nested_tensor=enable_nested_tensor).to(device)
            if not training:
                model = model.eval()
            result = model(encoder_input, src_key_padding_mask=mask)
            ref_output = perm_fn(torch.tensor([[[1.695949, -0.357635, -0.893077, -0.445238],
                                                [1.695955, -0.357639, -0.893050, -0.445266]],
                                               [[1.695948, -0.357634, -0.893082, -0.445233],
                                                [1.695950, -0.357635, -0.893077, -0.445238]],
                                               [[1.695951, -0.357636, -0.893069, -0.445246],
                                                [1.695955, -0.357639, -0.893052, -0.445264]],
                                               [[1.695952, -0.357636, -0.893066, -0.445249],
                                                [1.695957, -0.357641, -0.893041, -0.445276]],
                                               [[1.695946, -0.357632, -0.893095, -0.445220],
                                                [1.695952, -0.357637, -0.893065, -0.445251]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

            model = nn.TransformerEncoder(encoder_layer, 6, norm=norm,
                                          enable_nested_tensor=enable_nested_tensor).to(device)
            if not training:
                model = model.eval()
            result = model(encoder_input, src_key_padding_mask=mask)
            ref_output = perm_fn(torch.tensor([[[1.695955, -0.357639, -0.893051, -0.445265],
                                                [1.695955, -0.357639, -0.893051, -0.445265]],
                                               [[1.695955, -0.357639, -0.893051, -0.445265],
                                                [1.695955, -0.357639, -0.893051, -0.445265]],
                                               [[1.695955, -0.357639, -0.893051, -0.445265],
                                                [1.695955, -0.357639, -0.893051, -0.445265]],
                                               [[1.695955, -0.357639, -0.893051, -0.445265],
                                                [1.695955, -0.357639, -0.893051, -0.445265]],
                                               [[1.695955, -0.357639, -0.893051, -0.445265],
                                                [1.695955, -0.357639, -0.893051, -0.445265]]]
                                              )).to(device)
            self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
            torch.testing.assert_close(result, ref_output, rtol=1e-7, atol=1e-5)

        # TODO: remove set default dtype to double by making ref_output more precise.
        # Added because this test was copied from test_nn.py, which has default
        # dtype double. If default dtype is float, tests will say tensors not close because
        # ref output precision too low
        with set_default_dtype(torch.double):
            if training:
                cm = contextlib.nullcontext()
            else:
                cm = torch.no_grad()  # transformer fast path requires no grad
            with cm:
                _test(batch_first, training, enable_nested_tensor)

    @xfailIfNoAcceleratorTriton
    @tf32_off()
    def test_transformer_encoder_layer_fwd_fake(self, device):
        model = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                d_model=128,
                nhead=8,
                dim_feedforward=256,
                dropout=0.0,
                batch_first=True,
            ),
            num_layers=2,
        ).to(device).eval()

        x = torch.rand(2, 10, 128, device=device)
        eager_out = model(x)

        compiled_model = torch.compile(model, fullgraph=True, dynamic=True)
        compiled_out = compiled_model(x)

        self.assertEqual(eager_out, compiled_out)

    def test_transformer_encoder_layer_fwd_unbacked(self, device):
        # Regression for a data-dependent error in the meta rule for
        # _transformer_encoder_layer_fwd. The rule used to test
        # `src.numel() == 0` directly, which raises GuardOnDataDependentSymNode
        # when src has an unbacked (data-dependent) size during fake-tensor
        # tracing. Routing that check through guard_or_false lets an undecidable
        # size trace instead of erroring. Drive the fused op's meta with an
        # unbacked leading dim and assert it traces.
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(n_t):
            n = n_t.item()
            torch._check(n >= 0)
            embed_dim, num_heads = 16, 2
            src = torch.randn(n, 10, embed_dim, device=device)
            qkv_weight = torch.randn(3 * embed_dim, embed_dim, device=device)
            qkv_bias = torch.randn(3 * embed_dim, device=device)
            proj_weight = torch.randn(embed_dim, embed_dim, device=device)
            proj_bias = torch.randn(embed_dim, device=device)
            norm_weight_1 = torch.randn(embed_dim, device=device)
            norm_bias_1 = torch.randn(embed_dim, device=device)
            norm_weight_2 = torch.randn(embed_dim, device=device)
            norm_bias_2 = torch.randn(embed_dim, device=device)
            ffn_weight_1 = torch.randn(4 * embed_dim, embed_dim, device=device)
            ffn_bias_1 = torch.randn(4 * embed_dim, device=device)
            ffn_weight_2 = torch.randn(embed_dim, 4 * embed_dim, device=device)
            ffn_bias_2 = torch.randn(embed_dim, device=device)
            return torch.ops.aten._transformer_encoder_layer_fwd(
                src, embed_dim, num_heads, qkv_weight, qkv_bias,
                proj_weight, proj_bias, False, False, 1e-5,
                norm_weight_1, norm_bias_1, norm_weight_2, norm_bias_2,
                ffn_weight_1, ffn_bias_1, ffn_weight_2, ffn_bias_2, None, None,
            )

        # Without the fix this raises GuardOnDataDependentSymNode while tracing.
        make_fx(fn, tracing_mode="symbolic")(torch.tensor(3, device=device))

    @xfailIfNoAcceleratorTriton
    def test_transformer_encoder_layer_fwd_noncontiguous(self, device):
        # The fused kernel always returns a contiguous tensor, so its meta rule
        # must not hand back the strides of a non-contiguous src: inductor asserts
        # the fallback's runtime metadata against them.
        model = torch.nn.TransformerEncoderLayer(
            d_model=16,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        ).to(device).eval()

        x = torch.rand(4, 64, 16, device=device).transpose(1, 2).contiguous().transpose(1, 2)
        self.assertFalse(x.is_contiguous())

        with torch.no_grad():
            eager_out = model(x)
            compiled_out = torch.compile(model, fullgraph=True)(x)

        self.assertEqual(eager_out.stride(), compiled_out.stride())
        self.assertEqual(eager_out, compiled_out)



    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Platform does not support pre-SM80 hardware"
    )
    def test_math_backend_high_precision(self, device):
        xq = torch.rand([1, 128, 2, 80], device=device, dtype=torch.bfloat16) * 5
        xk = torch.rand([1, 128, 2, 80], device=device, dtype=torch.bfloat16) * 5
        xv = torch.randn([1, 128, 2, 80], device=device, dtype=torch.bfloat16)
        mask = None

        def scaled_dot_product_attention(
            xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, mask: torch.Tensor | None, backend: SDPBackend
        ) -> torch.Tensor:
            n_rep = 1
            xq, xk, xv = (tensor.transpose(1, 2) for tensor in (xq, xk, xv))
            xk = xk.repeat_interleave(n_rep, dim=1)
            xv = xv.repeat_interleave(n_rep, dim=1)

            with sdpa_kernel(backends=[backend]):
                attn_output = F.scaled_dot_product_attention(
                    xq, xk, xv, attn_mask=mask, dropout_p=0.0
                )
            return attn_output.transpose(1, 2)

        # torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp is CUDA-only;
        # on other accelerators the math backend already runs at high precision
        # for fp16/bf16, so low vs high precision paths are identical.
        device_type = torch.device(device).type
        if device_type == "cuda":
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
        sdp_math_low_prec_out = scaled_dot_product_attention(xq, xk, xv, mask, SDPBackend.MATH)
        if device_type == "cuda":
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        sdp_math_high_prec_out = scaled_dot_product_attention(xq, xk, xv, mask, SDPBackend.MATH)

        sdp_math_fp64_out_ref = scaled_dot_product_attention(
            xq.double(), xk.double(), xv.double(), mask, SDPBackend.MATH
        ).bfloat16()

        torch.testing.assert_close(sdp_math_high_prec_out, sdp_math_fp64_out_ref, atol=1e-2, rtol=1e-2)

        if device_type == "cuda":
            with self.assertRaisesRegex(AssertionError, "Tensor-likes are not close"):
                torch.testing.assert_close(sdp_math_low_prec_out, sdp_math_fp64_out_ref, atol=1e-2, rtol=1e-2)

    @onlyAccelerator
    @parametrize("nb_heads", [1, 8])
    @parametrize("bias", [True, False])
    def test_mha_native_args(self, device, nb_heads, bias):

        B, L, F = 8, 100, 128
        batch_first = True
        fast_path = True
        use_pad_mask = (bias % 2) == 1

        mha = nn.MultiheadAttention(
            embed_dim=F,
            num_heads=nb_heads,
            batch_first=batch_first,
            bias=bias
        ).to(device)
        mha.eval()

        ctx = torch.no_grad if fast_path else contextlib.nullcontext
        with ctx():
            x = torch.randn(B, L, F, device=device)
            if not batch_first:
                x = x.transpose(0, 1)

            pad_mask = None
            if use_pad_mask:
                pad_mask = torch.zeros((B, L), dtype=torch.bool, device=device)

            mha(query=x, key=x, value=x, key_padding_mask=pad_mask)

    def test_kpm_mask_trailing_column_with_nested_tensor(self, device):
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=512,
            activation='gelu',
            norm_first=False,
            batch_first=False,
        )
        transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3, enable_nested_tensor=True).to(device)

        x = torch.randn(10, 6, 256).to(device)
        mask = torch.ones(6, 10)
        mask[0, :] = 0  # here I masked 5 columns instead of just one
        mask = mask.bool().to(device)
        out = transformer_encoder(src=x, src_key_padding_mask=mask)
        self.assertEqual(out.shape[1], 6)

    # CPU unit test has_torch_functions in test environment,
    #   preventing successful completion
    @skipIfCppFakeTensor("no nested tensor support")
    @onlyAccelerator
    def test_with_nested_tensor_input(self, device):
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=512,
            activation='gelu',
            norm_first=False,
            batch_first=True,
        )
        transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3, enable_nested_tensor=True).to(device)

        transformer_encoder.eval()
        with torch.no_grad():
            x = torch.randn(6, 10, 256).to(device)
            mask = torch.ones(6, 10)
            mask[0, 0:] = 0  # here I masked 5 columns instead of just one
            mask[2, 2:] = 0  # here I masked 5 columns instead of just one
            mask[4, 4:] = 0  # here I masked 5 columns instead of just one
            mask[5, 8:] = 0  # here I masked 5 columns instead of just one
            mask = mask.bool().to(device)
            x = torch._nested_tensor_from_mask(x, mask.logical_not(), mask_check=False)
            out = transformer_encoder(src=x, src_key_padding_mask=None)

        self.assertEqual(out.is_nested, True)

    @tf32_on_and_off(0.003)
    @parametrize("batch_size", [1, 5])
    @parametrize("input_dim,attn_mask_dim,is_causal",
                 [(3, None, False), (3, 2, False), (3, 2, True), (3, 3, False), (3, 3, True),
                  (4, None, False), (4, 2, False), (4, 2, True), (4, 4, False), (4, 4, True)],
                 name_fn=lambda input_dim, attn_dim, is_causal: (
                     f"{input_dim}D_input_dim_" + (
                         f"{attn_dim}D_{'causal_' if is_causal else ''}attn_mask"
                         if attn_dim is not None else "no_attn_mask")))
    @parametrize("dropout_p", [0.0, 0.2, 0.5])
    @sdpa_kernel(backends=[SDPBackend.MATH])
    def test_scaled_dot_product_attention(self, device, batch_size, input_dim, attn_mask_dim, is_causal, dropout_p):
        def sdp_ref(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=0.0):
            E = q.size(-1)
            q = q / math.sqrt(E)
            # (B, Nt, E) x (B, E, Ns) -> (B, Nt, Ns)
            if attn_mask is not None:
                attn = torch.baddbmm(attn_mask, q, k.transpose(-2, -1))
            else:
                attn = torch.bmm(q, k.transpose(-2, -1))

            attn = torch.nn.functional.softmax(attn, dim=-1)
            if dropout_p > 0.0:
                attn = torch.nn.functional.dropout(attn, p=dropout_p)
            # (B, Nt, Ns) x (B, Ns, E) -> (B, Nt, E)
            output = torch.bmm(attn, v)
            return output
        # TODO: Support cross-device / dtype testing properly when instantiate_device_type_tests() is used.
        dtypes = [torch.double, torch.float]
        for dtype in dtypes:
            N = batch_size

            def rand_tensor(*shape):
                return torch.randn(shape, device=device, dtype=dtype)

            # This test compares python and C++ implementations of SDP.
            N_prime, L, S, E = 2, 4, 3, 6
            if input_dim == 3:
                query = rand_tensor(N, L, E)
                key = rand_tensor(N, S, E)
                value = rand_tensor(N, S, E)
            elif input_dim == 4:
                query = rand_tensor(N, N_prime, L, E)
                key = rand_tensor(N, N_prime, S, E)
                value = rand_tensor(N, N_prime, S, E)
            else:
                self.fail(f'Invalid input_dim {input_dim} encountered in SDP test')

            attn_mask = None
            if attn_mask_dim is not None:
                if attn_mask_dim not in [2, input_dim]:
                    raise AssertionError(f"attn_mask_dim should be 2 or {input_dim}, got {attn_mask_dim}")
                mask_size = (L, S) if attn_mask_dim == 2 else ((N, L, S) if input_dim == 3 else (N, N_prime, L, S))
                attn_mask = (torch.ones(mask_size, device=device, dtype=torch.bool).tril() if is_causal
                             else torch.randint(0, 2, size=mask_size, device=device, dtype=torch.bool))

            with freeze_rng_state():
                # Python impl only supports float mask and 3D inputs.
                attn_mask_float = attn_mask
                if attn_mask_float is not None:
                    attn_mask_float = torch.zeros_like(attn_mask, dtype=query.dtype)
                    attn_mask_float.masked_fill_(attn_mask.logical_not(), float("-inf"))
                q, k, v = query.view(-1, L, E), key.view(-1, S, E), value.view(-1, S, E)
                a = attn_mask_float
                if a is not None and attn_mask_dim > 3:
                    a = a.view(-1, L, S)
                expected = sdp_ref(q, k, v, attn_mask=a, dropout_p=dropout_p)
                if input_dim > 3:
                    expected = expected.view(-1, N_prime, L, E)

            with freeze_rng_state():
                if is_causal:
                    # NB: Don't pass attn_mask here
                    actual = torch.nn.functional.scaled_dot_product_attention(
                        query, key, value, None, dropout_p, is_causal)

                    # Error case: both explicit attn_mask and is_causal are set
                    with self.assertRaisesRegex(RuntimeError,
                                                "Explicit attn_mask should not be set when is_causal=True"):
                        torch.nn.functional.scaled_dot_product_attention(
                            query, key, value, attn_mask, dropout_p, is_causal)
                else:
                    actual = torch.nn.functional.scaled_dot_product_attention(
                        query, key, value, attn_mask, dropout_p, is_causal)
                    # This test the fully masked out rows case
                if torch.isnan(expected).any():
                    row_sums = attn_mask.sum(dim=-1)
                    masked_out_rows = (row_sums == 0)

                    for _ in range((input_dim - attn_mask_dim) - 1):
                        masked_out_rows = masked_out_rows.unsqueeze(0)

                    masked_out_rows = masked_out_rows.expand(expected.shape[:-1])
                    # Slice out the fully masked rows from expected and actual
                    expected_masked_out = expected[masked_out_rows]
                    actual_masked_out = actual[masked_out_rows]

                    expected_all_nan = torch.isnan(expected_masked_out).all()
                    actual_all_zero = (actual_masked_out.abs().sum() == 0)

                    self.assertTrue(expected_all_nan)
                    self.assertTrue(actual_all_zero)
                    return

                self.assertEqual(actual, expected)

        if attn_mask_dim is None:
            q = q.double().clone()
            k = k.double().clone()
            v = v.double().clone()
            q.requires_grad_()
            k.requires_grad_()
            v.requires_grad_()

            if not gradcheck(lambda *args, **kwargs: wrapper_set_seed(sdp_ref, *args, **kwargs),
                             (q, k, v, attn_mask, dropout_p)):
                raise AssertionError("gradcheck failed for sdp_ref")
            if not gradcheck(lambda *args, **kwargs:
                             wrapper_set_seed(torch.nn.functional.scaled_dot_product_attention, *args, **kwargs),
                             (q, k, v, attn_mask, dropout_p)):
                raise AssertionError("gradcheck failed for scaled_dot_product_attention")

        def test_incompatible_mask(self, device):
            def ones_tensor(*shape):
                return torch.ones(shape, dtype=torch.float32)
            S, L, E, H = 1, 2, 4, 1
            qkv = ones_tensor(S, L, E)

            mha = nn.MultiheadAttention(E, H)
            mha.in_proj_weight = Parameter(torch.ones((E * 3, E)))
            mha.out_proj.weight = Parameter(torch.ones((E, E)))
            qkv = qkv.to(float)
            kpm = ones_tensor(S, L) * float("-inf")
            am = ones_tensor(L, L).to(bool)

            def func():
                return mha(qkv, qkv, qkv, need_weights=False, key_padding_mask=kpm, attn_mask=am)

            self.assertRaises(RuntimeError, func)



    def test_transformer_bias_is_none(self, device):
        batch_size = 2
        seqlen = 3
        d_model = 8
        nhead = 4

        encoder_layer = torch.nn.TransformerEncoderLayer(d_model, nhead, bias=False, batch_first=True, device=device)
        encoder_layer.eval()
        x = torch.randn(batch_size, seqlen, d_model, device=device)
        # runs without error
        encoder_layer(x)

        with self.assertWarnsRegex(UserWarning, "encoder_layer.self_attn was passed bias=False"):
            encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=1).eval()
            encoder(x)

        with self.assertWarnsRegex(UserWarning, "self_attn was passed bias=False"):
            transformer = torch.nn.Transformer(
                d_model=d_model, nhead=nhead, bias=False, batch_first=True, device=device
            ).eval()
            transformer(x, x)

    def test_train_with_is_causal(self, device):
        # training with is_causal
        S, L, E, H = 1, 2, 2, 1
        layer = nn.TransformerEncoderLayer(
            d_model=2,
            dim_feedforward=4,
            nhead=H,
            batch_first=True,
            activation="gelu",
            dropout=0,
        )
        criterion = nn.MSELoss()
        encoder = nn.TransformerEncoder(layer, 2).to(device)
        optimizer = optim.SGD(encoder.parameters(), lr=0.1, momentum=0.9)
        encoder.train()
        optimizer.zero_grad()
        inputs = torch.randn(S, L, E).to(device)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            inputs.size(1), device=device
        )

        outputs = encoder(inputs, mask=mask, is_causal=True)

        loss = criterion(outputs[:, 0:2, :], inputs[:, 0:2, :])
        loss.backward()
        optimizer.step()

        # inference with is_causal
        t_qvk = torch.randn((S, L, E), device=device, dtype=torch.float32)
        mha = nn.MultiheadAttention(E, H).to(device)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            S, device=device
        )

        attn_out, _ = mha(t_qvk, t_qvk, t_qvk, attn_mask=mask, is_causal=True)

        # Can't give only is_causal
        with self.assertRaises(RuntimeError):
            mha(t_qvk, t_qvk, t_qvk, is_causal=True)

        # # Passing a causal mask sets is_causal to 1
        causal_mask = torch.triu(
            torch.ones(L, L, device=inputs.device) * float('-inf'), diagonal=1
        ).to(torch.bool)

        mock_layer = MagicMock(torch.nn.MultiheadAttention(E, H), return_value=inputs)
        encoder.layers[1] = mock_layer
        outputs = encoder(inputs, mask=causal_mask)
        mock_layer.assert_called_with(ANY, src_mask=ANY, is_causal=True, src_key_padding_mask=ANY)

        # check expected numerical values with all kernels
        self.is_causal_kernels([SDPBackend.MATH], device)

    def is_causal_kernels(self, kernels, device):
        def ones_tensor(*shape):
            return torch.ones(shape, device=device, dtype=torch.float32).to(device)
        S, L, E, H = 1, 2, 4, 1
        qkv = ones_tensor(S, L, E)

        mha = nn.MultiheadAttention(E, H).to(device)
        mha.in_proj_weight = Parameter(torch.ones((E * 3, E), device=device))
        mha.out_proj.weight = Parameter(torch.ones((E, E), device=device))
        expected = torch.ones(size=(S, L, E)).to(device) * 16
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            qkv.size(1), device=device
        )

        for kernel in kernels:
            with sdpa_kernel(backends=[kernel]):
                actual, _ = mha(qkv, qkv, qkv, attn_mask=mask, need_weights=False, is_causal=True)
                self.assertTrue(torch.equal(actual, expected))

                if kernel != SDPBackend.MATH:
                    # fails with embedding size not multiple of 4
                    with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                        qkv_f, mha_f = ones_tensor(S, L, 2), nn.MultiheadAttention(2, H).to(device)
                        mask = torch.nn.Transformer.generate_square_subsequent_mask(
                            qkv_f.size(1), device=device
                        )
                        _ = mha_f(qkv_f, qkv_f, qkv_f, attn_mask=mask, need_weights=False, is_causal=True)
                        torch.accelerator.synchronize()

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Platform does not support fused SDPA or pre-SM80 hardware"
    )
    def test_is_causal_gpu(self, device):
        self.is_causal_kernels([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION], device)


    @unittest.skipIf(TEST_WITH_CROSSREF, 'Fastpath not available with crossref')
    @torch.no_grad()
    def test_disable_fastpath(self, device):
        def _test_te_fastpath_called(model, args, kwargs=None, return_value=None, is_called=True):
            if kwargs is None:
                kwargs = {}
            with patch('torch._transformer_encoder_layer_fwd') as fastpath_mock:
                fastpath_mock.return_value = return_value
                model(*args, **kwargs)
                self.assertTrue(fastpath_mock.called == is_called)

        def _test_mha_fastpath_called(model, args, kwargs=None, return_value=None, is_called=True):
            if kwargs is None:
                kwargs = {}
            with patch('torch._native_multi_head_attention') as fastpath_mock:
                fastpath_mock.return_value = return_value
                model(*args, **kwargs)
                self.assertTrue(fastpath_mock.called == is_called)

        inp = torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.float32, device=device)
        src_key_padding_mask = torch.tensor([[1, 0, 1]], dtype=torch.bool, device=device)
        te_return_value = torch.ones((1, 3, 2), dtype=torch.float32)

        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=2, nhead=2, dim_feedforward=8, batch_first=True)
        te = torch.nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=True, mask_check=True)
        te = te.to(device).eval()

        t = torch.nn.Transformer(d_model=2, nhead=2, batch_first=True, device=device).eval()
        src = torch.tensor([[[0, 1], [2, 3], [4, 5]]], dtype=torch.float32, device=device)
        tgt = torch.tensor([[[0, 1], [2, 3], [4, 5], [6, 7]]], dtype=torch.float32, device=device)
        t_return_value = torch.ones((1, 3, 2), dtype=torch.float32, device=device)

        mha = nn.MultiheadAttention(2, 2, batch_first=True, device=device).eval()
        q = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.float32, device=device)
        mha_return_value = torch.ones((1, 3, 2), dtype=torch.float32, device=device)

        _test_te_fastpath_called(
            te, (inp,), kwargs={'src_key_padding_mask': src_key_padding_mask},
            return_value=te_return_value, is_called=True
        )
        _test_te_fastpath_called(t, (src, tgt), return_value=t_return_value, is_called=True)
        _test_mha_fastpath_called(mha, (q, q, q,), return_value=mha_return_value, is_called=True)

        torch.backends.mha.set_fastpath_enabled(False)
        _test_te_fastpath_called(
            te, (inp,), kwargs={'src_key_padding_mask': src_key_padding_mask},
            return_value=te_return_value, is_called=False
        )
        _test_te_fastpath_called(t, (src, tgt), return_value=t_return_value, is_called=False)
        _test_mha_fastpath_called(mha, (q, q, q,), return_value=mha_return_value, is_called=False)

        torch.backends.mha.set_fastpath_enabled(True)
        _test_te_fastpath_called(
            te, (inp,), kwargs={'src_key_padding_mask': src_key_padding_mask},
            return_value=te_return_value, is_called=True
        )
        _test_te_fastpath_called(t, (src, tgt), return_value=t_return_value, is_called=True)
        _test_mha_fastpath_called(mha, (q, q, q,), return_value=mha_return_value, is_called=True)


class TestSDPAFailureModes(NNTestCase):
    """ Used to test the failure modes of scaled_dot_product_attention
    """
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True

    @parametrize(
        "backend",
        [
            None,
            SDPBackend.ERROR,
            SDPBackend.MATH,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.OVERRIDEABLE,
        ],
        name_fn=lambda backend: "default" if backend is None else backend.name.lower(),
    )
    def test_attn_mask_and_is_causal_errors_before_dispatch(self, device, backend):
        q = torch.randn(2, 4, 8, 16, device=device)
        k = torch.randn(2, 4, 8, 16, device=device)
        v = torch.randn(2, 4, 8, 16, device=device)
        attn_mask = torch.zeros(8, 8, device=device)

        expected_error = "_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True"
        context = contextlib.nullcontext() if backend is None else sdpa_kernel(backends=[backend])
        with context:
            with self.assertRaisesRegex(RuntimeError, expected_error):
                F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=True)

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION or TEST_WITH_ROCM or not (isSM8XDevice or isSM120Device),
        "Does not support fused SDPA or not SM86+ hardware",
    )
    @parametrize("head_dim", [193, 256])
    @parametrize("dropout_p", [0.0, 0.2])
    def test_flash_backward_failure_sm86plus(self, device, head_dim: int, dropout_p: float):
        dtype = torch.float16
        make_tensor = partial(torch.rand, device=device, dtype=dtype)
        # See check_requires_grad_and_head_dim_gt192_constraints_on_sm86_89_or_120_121
        # in aten/src/ATen/native/transformers/cuda/sdp_utils.cpp.
        size = (2, 2, 4, head_dim)
        q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, None, 0.0, False)

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            # Should not fail because inputs don't require grad
            flash_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, None, 0.0, False)

            self.assertEqual(math_ref, flash_ref, atol=1e-3, rtol=1e-3)

            # Should fail because inputs require grad
            q = make_tensor(size, requires_grad=True)
            k = make_tensor(size, requires_grad=True)
            v = make_tensor(size, requires_grad=True)
            if 192 < head_dim <= 224 or (head_dim > 224 and dropout_p != 0.0):
                self.assertRaises(
                    RuntimeError,
                    lambda: torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, None, dropout_p, False
                    ),
                )
            else:
                flash_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, None, dropout_p, False)

    @onlyAccelerator
    @skipIfMPS   # No viable backend for scaled_dot_product_attention was found on MPS
    def test_dispatch_fails_no_backend(self, device):
        dtype = torch.float16
        with sdpa_kernel(backends=[SDPBackend.ERROR]):
            size = (2, 3, 4)
            q = torch.randn(size, device=device, dtype=dtype)
            k = torch.randn(size, device=device, dtype=dtype)
            v = torch.randn(size, device=device, dtype=dtype)
            self.assertRaisesRegex(RuntimeError, "No viable backend for scaled_dot_product_attention was found.",
                                   lambda: torch._fused_sdp_choice(q, k, v))
            self.assertRaisesRegex(RuntimeError, "No viable backend for scaled_dot_product_attention was found.",
                                   lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))

    @onlyAccelerator
    @skipIfXpu(msg="torch-xpu-ops/issues/4915")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Does not support fused scaled dot product attention")
    @parametrize(
        "kernel",
        PLATFORM_SPECIFIC_SDPA,
    )
    def test_fused_inputs_dim_3(self, device, kernel: SDPBackend):
        size = (2, 3, 8)
        dtype = torch.float16
        q = torch.randn(size, device=device, dtype=dtype)
        k = torch.randn(size, device=device, dtype=dtype)
        v = torch.randn(size, device=device, dtype=dtype)
        attn_mask = (
            None
            if kernel == SDPBackend.FLASH_ATTENTION
            else torch.randn(3, 3, device=device, dtype=dtype)
        )

        with sdpa_kernel(backends=[kernel]):
            self.assertEqual(
                torch._fused_sdp_choice(q, k, v, attn_mask), kernel.value
            )
            expected = torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attn_mask
            ).squeeze(0)
            actual = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask
            )

        self.assertEqual(actual, expected)

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Does not support fused scaled dot product attention")
    @parametrize(
        "kernel",
        PLATFORM_SPECIFIC_SDPA,
    )
    def test_invalid_fused_inputs_broadcast(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            #  Fused Kernels don't support broadcasting for dense inputs
            dtype = torch.float16
            size = (2, 4, 3, 8)
            size_broadcast = (1, 4, 3, 8)
            q = torch.randn(size_broadcast, device=device, dtype=dtype)
            k = torch.randn(size, device=device, dtype=dtype)
            v = torch.randn(size, device=device, dtype=dtype)
            self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, None, 0.0, False))

    def test_zero_sequence_lengths(self, device):
        dtype = torch.float16
        make_tensor = partial(torch.rand, device=device, dtype=dtype)
        size = SdpaShape(2, 2, 0, 8)
        q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, None, 0.0, False)
        self.assertEqual(out.shape, (2, 2, 0, 8))
        self.assertEqual(out, torch.zeros(2, 2, 0, 8, dtype=dtype, device=device))

    @skipIfTorchDynamo("mark_dynamic is not traceable")
    def test_sdpa_unbacked_no_dde(self, device):
        """
        Test that scaled_dot_product_attention with dynamic symbolic dimensions
        does not raise GuardOnDataDependentSymNode when checking for empty tensors.
        This tests the TORCH_GUARD_OR_FALSE fix in attention.cpp.
        Regression test for D94287846.
        """

        def func(q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

        dtype = torch.float32
        q = torch.rand(4, 2, 8, 16, dtype=dtype, device=device)
        k = torch.rand(4, 2, 8, 16, dtype=dtype, device=device)
        v = torch.rand(4, 2, 8, 16, dtype=dtype, device=device)

        torch._dynamo.mark_dynamic(q, 0)
        torch._dynamo.mark_dynamic(k, 0)
        torch._dynamo.mark_dynamic(v, 0)

        torch._dynamo.reset()
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(q, k, v)
        expected = func(q, k, v)
        self.assertEqual(result.shape, expected.shape)

    @skipIfTorchDynamo("mark_dynamic is not traceable")
    def test_sdpa_empty_unbacked_no_dde(self, device):
        """
        Test that scaled_dot_product_attention with zero sequence length and
        dynamic dimensions does not raise GuardOnDataDependentSymNode.
        This tests the early return path in attention.cpp with symbolic shapes.
        Regression test for D94287846.
        """

        def func(q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

        dtype = torch.float32
        q = torch.rand(2, 2, 0, 8, dtype=dtype, device=device)
        k = torch.rand(2, 2, 0, 8, dtype=dtype, device=device)
        v = torch.rand(2, 2, 0, 8, dtype=dtype, device=device)

        torch._dynamo.mark_dynamic(q, 2)
        torch._dynamo.mark_dynamic(k, 2)
        torch._dynamo.mark_dynamic(v, 2)

        torch._dynamo.reset()
        compiled_func = torch.compile(func, fullgraph=True, backend="eager")
        result = compiled_func(q, k, v)
        self.assertEqual(result.shape, (2, 2, 0, 8))

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Does not support fused scaled dot product attention")
    @parametrize("kernel", PLATFORM_SPECIFIC_SDPA)
    def test_invalid_last_dim_stride(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # Passing in a q,k,v with last dim stride not equal to 1 will error
            dtype = torch.float16
            make_tensor = partial(torch.rand, device=device, dtype=dtype)
            size = SdpaShape(2, 2, 8, 8)
            q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
            q.as_strided_(size, [2, 2, 2, 2])
            with self.assertWarnsRegex(UserWarning, "All fused kernels require the last dimension of the input to have stride 1."):
                self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False))

    @onlyAccelerator
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION
        or not PLATFORM_SUPPORTS_CUDNN_ATTENTION,
        "Efficient or cuDNN Attention was not built for this system",
    )
    @parametrize("kernel", [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION])
    def test_mask_invalid_last_dim_stride(self, device, kernel):
        with sdpa_kernel(backends=[kernel]):
            dtype = torch.float16
            make_tensor = partial(torch.rand, device=device, dtype=dtype)
            size = SdpaShape(2, 2, 8, 8)
            q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
            attn_mask = make_tensor((2, 2, 8, 8))
            # Passing in a attn_mask with last dim stride not equal to 1 will error
            attn_mask.as_strided_(size, [2, 2, 2, 2])

            with self.assertWarnsRegex(
                UserWarning,
                "GPU backends require attn_mask's last dimension to have stride 1 while the CPU does not",
            ):
                self.assertRaises(
                    RuntimeError,
                    lambda: torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, attn_mask, 0.0, False
                    ),
                )

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support SDPA or pre-SM80 hardware")
    @parametrize("fused_kernel", [SDPBackend.EFFICIENT_ATTENTION])
    def test_invalid_sdpa_kernel_grouped_query_attention_cuda(self, device, fused_kernel):
        rand_query = torch.rand(8, 8, 64, 64, device=device, dtype=torch.float16, requires_grad=True)
        rand_key = torch.rand(8, 4, 64, 64, device=device, dtype=torch.float16, requires_grad=True)
        rand_value = torch.rand(8, 4, 64, 64, device=device, dtype=torch.float16, requires_grad=True)

        with sdpa_kernel(fused_kernel):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                with self.assertWarnsRegex(UserWarning, "For dense inputs, both fused kernels require query, "
                                           "key and value to have"):
                    F.scaled_dot_product_attention(rand_query, rand_key, rand_value, dropout_p=0.0,
                                                   is_causal=False, enable_gqa=False)

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not flash_attention fused scaled dot product attention")
    @parametrize("kernel", PLATFORM_SPECIFIC_SDPA)
    def test_invalid_fused_inputs_head_dim(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # The embed dim per head is not divisible by 8 for flash attention
            dtype = torch.float16
            make_tensor = partial(torch.rand, device=device, dtype=dtype)
            size = SdpaShape(2, 2, 3, 9) if kernel == SDPBackend.EFFICIENT_ATTENTION else SdpaShape(2, 2, 3, 257)
            if TEST_WITH_ROCM:  # On ROCM, FA and EA share the backend GPU kernels
                size = SdpaShape(2, 2, 3, 513)
            q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
            self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, None, 0.0, False))

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Does not support fused scaled dot product attention")
    @parametrize(
        "kernel",
        PLATFORM_SPECIFIC_SDPA,
    )
    @skipIfXpu(msg="https://github.com/intel/torch-xpu-ops/issues/3128")
    def test_invalid_fused_inputs_invalid_dtype(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # Invalid dtype for both Flash Attention and Mem Efficient Attention
            size = SdpaShape(2, 2, 3, 16)
            make_tensor = partial(torch.rand, device=device, dtype=torch.float64)
            q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
            self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, None, 0.0, False))

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support flash attention")
    @parametrize("kernel", [SDPBackend.FLASH_ATTENTION])
    def test_invalid_fused_inputs_attn_mask_present(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # Failures for unsupported SDP args
            size = SdpaShape(2, 2, 3, 16)
            make_tensor = partial(torch.rand, size, device=device, dtype=torch.float16)
            q, k, v = make_tensor(), make_tensor(), make_tensor()
            # Non-None attention mask
            mask = torch.ones((2, 2, 3, 3), device=device, dtype=q.dtype)
            self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, mask, 0.0, False))

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support fused SDPA or pre-SM80 hardware")
    def test_unaligned_tensors(self, device):
        # The alignment is dependent on arch so we specify SM80OrLater
        dtype = torch.float16
        size = SdpaShape(2, 2, 8, 5)
        make_tensor = partial(torch.rand, size, device=device, dtype=dtype)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            ctxmgr = self.assertRaises(RuntimeError)
            with ctxmgr:
                torch.nn.functional.scaled_dot_product_attention(q, k, v, None, 0.0, False)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support mem efficient attention")
    @decorateIf(
        unittest.skip('sm80 or newer requires aligned mem efficient attention kernels'),
        lambda p: not TEST_WITH_ROCM and torch.device(p['device']).type == 'cuda' and (torch.cuda.get_device_capability(p['device'])[0] < 8),
    )
    def test_mem_efficient_attention_misaligned_data_ptr_sm80_or_later(self, device):
        is_rocm = TEST_WITH_ROCM
        if not is_rocm and torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("sm80 or newer requires aligned mem efficient attention kernels")
        # fp32 mem-efficient attention is AOTriton-only. With CK preferred,
        # dispatch falls back to MATH and the EFFICIENT-only call has no kernel.
        if is_rocm and torch.backends.cuda.preferred_rocm_fa_library() == torch._C._ROCmFABackend.Ck:
            self.skipTest("CK does not implement fp32 mem-efficient attention")

        B, H, S, D = 6, 4, 64, 64
        # Nonzero values: an all-zero QKV matches every backend even if a
        # kernel reads the misaligned pointers incorrectly.
        storage = torch.randn(B * H * S * D + 4, dtype=torch.float32, device=device)
        q = storage[1:1 + B * H * S * D].view(B, H, S, D)
        k = storage[2:2 + B * H * S * D].view(B, H, S, D)
        v = storage[3:3 + B * H * S * D].view(B, H, S, D)
        alignment_bytes = 4 * q.element_size()
        self.assertNotEqual(q.data_ptr() % alignment_bytes, 0)
        self.assertNotEqual(k.data_ptr() % alignment_bytes, 0)
        self.assertNotEqual(v.data_ptr() % alignment_bytes, 0)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            # ROCm does not apply the CUTLASS sm80 pointer-alignment gate
            # (check_data_ptr_alignment_mem_efficient is a no-op). AOTriton
            # mem-efficient attention stays eligible for misaligned QKV.
            expected_backend = (
                SDPBackend.EFFICIENT_ATTENTION if is_rocm else SDPBackend.MATH
            )
            self.assertEqual(torch._fused_sdp_choice(q, k, v), expected_backend.value)
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        self.assertEqual(actual, expected)

        if is_rocm:
            with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                actual_me = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            self.assertEqual(actual_me, expected)
        else:
            with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                with self.assertWarnsRegex(UserWarning, "storage offsets"):
                    self.assertRaisesRegex(
                        RuntimeError,
                        "No available kernel|No viable backend",
                        lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v),
                    )

    @onlyCUDA
    @unittest.skipIf(TEST_WITH_ROCM, "CUTLASS mem efficient attention alignment check is CUDA-only")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support mem efficient attention")
    @decorateIf(
        unittest.skip('sm80 or newer requires aligned mem efficient attention kernels'),
        lambda p: torch.device(p['device']).type == 'cuda' and torch.cuda.get_device_capability(p['device'])[0] < 8,
    )
    def test_mem_efficient_attention_misaligned_batch_stride_sm80_or_later(self, device):
        if torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("sm80 or newer requires aligned mem efficient attention kernels")

        # The kernel itself does not check the batch stride.
        B, H, S, D = 2, 2, 64, 64
        q = torch.randn(B, H * S * D + 1, dtype=torch.float16, device=device)[:, :H * S * D].view(B, H, S, D)
        k = torch.randn(B, H, S, D, dtype=torch.float16, device=device)
        v = torch.randn(B, H, S, D, dtype=torch.float16, device=device)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            self.assertEqual(torch._fused_sdp_choice(q, k, v), SDPBackend.MATH.value)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, "storage offsets and strides"):
                self.assertRaisesRegex(
                    RuntimeError,
                    "No available kernel",
                    lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v),
                )

    def _skip_if_fused_backend_unsupported(self, backend):
        if backend == SDPBackend.FLASH_ATTENTION and not PLATFORM_SUPPORTS_FLASH_ATTENTION:
            self.skipTest("Flash attention is not supported")
        if backend == SDPBackend.CUDNN_ATTENTION and not PLATFORM_SUPPORTS_CUDNN_ATTENTION:
            self.skipTest("cuDNN attention is not supported")

    def _make_misaligned(self, layout, B, H, S, D, device, requires_grad=False):
        # "offset" misaligns the data pointer, "stride" misaligns every row but the first,
        # "expanded" misaligns the data pointer of a tensor broadcast over heads.
        if layout == "offset":
            storage = torch.randn(B * H * S * D + 1, dtype=torch.float16, device=device, requires_grad=requires_grad)
            return storage[1:].view(B, S, H, D).transpose(1, 2)
        if layout == "expanded":
            storage = torch.randn(B * S * D + 1, dtype=torch.float16, device=device, requires_grad=requires_grad)
            return storage[1:].view(B, 1, S, D).expand(B, H, S, D)
        storage = torch.randn(B, H, S, D + 1, dtype=torch.float16, device=device, requires_grad=requires_grad)
        return storage[..., :D]

    @onlyCUDA
    @unittest.skipIf(TEST_WITH_ROCM, "Flash and cuDNN attention alignment checks are CUDA-only")
    @parametrize("backend", [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])
    @parametrize("misaligned", ["query", "key", "value"])
    @parametrize("layout", ["offset", "stride", "expanded"])
    @decorateIf(
        unittest.skip('Flash attention is not supported'),
        lambda p: p["backend"] == SDPBackend.FLASH_ATTENTION and not PLATFORM_SUPPORTS_FLASH_ATTENTION,
    )
    @decorateIf(
        unittest.skip('cuDNN attention is not supported'),
        lambda p: p["backend"] == SDPBackend.CUDNN_ATTENTION and not PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    )
    def test_fused_attention_misaligned_inputs(self, device, backend, misaligned, layout):
        self._skip_if_fused_backend_unsupported(backend)
        B, H, S, D = 2, 2, 64, 64
        make_tensor = partial(torch.randn, B, H, S, D, dtype=torch.float16, device=device, requires_grad=True)
        tensors = {name: make_tensor() for name in ["query", "key", "value"]}
        tensors[misaligned] = self._make_misaligned(layout, B, H, S, D, device, requires_grad=True)
        q, k, v = tensors["query"], tensors["key"], tensors["value"]
        grad_out = torch.randn(B, H, S, D, dtype=torch.float16, device=device)

        # SDPA copies misaligned inputs into aligned memory instead of falling back.
        # The default priority order puts math ahead of cuDNN before SM90.
        with sdpa_kernel(backends=[backend, SDPBackend.MATH], set_priority=True):
            self.assertEqual(torch._fused_sdp_choice(q, k, v), backend.value)
        with sdpa_kernel(backends=[backend]):
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            # The copy keeps the input's layout, so the output strides match an aligned input's.
            aligned_q = q.detach().clone(memory_format=torch.preserve_format)
            aligned = torch.nn.functional.scaled_dot_product_attention(aligned_q, k, v)
            self.assertEqual(actual.stride(), aligned.stride())
        actual_grads = torch.autograd.grad(actual, (q, k, v), grad_out)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        expected_grads = torch.autograd.grad(expected, (q, k, v), grad_out)
        self.assertEqual(actual, expected, atol=2e-3, rtol=2e-3)
        self.assertEqual(actual_grads, expected_grads, atol=2e-3, rtol=2e-3)

        # The private ops bypass SDPA and must not launch kernels on misaligned memory.
        with self.assertRaisesRegex(RuntimeError, "16-byte"):
            if backend == SDPBackend.FLASH_ATTENTION:
                torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)
            else:
                torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, False)

    @onlyCUDA
    @unittest.skipIf(TEST_WITH_ROCM, "cuDNN attention alignment checks are CUDA-only")
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention is not supported")
    def test_cudnn_attention_misaligned_attn_mask(self, device):
        B, H, S, D = 2, 2, 64, 64
        make_tensor = partial(torch.randn, B, H, S, D, dtype=torch.float16, device=device)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        # Only the distinct elements of the expanded mask are copied.
        mask = torch.randn(S * S + 1, dtype=torch.float16, device=device)[1:].view(1, 1, S, S).expand(B, H, S, S)

        with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
        self.assertEqual(actual, expected, atol=2e-3, rtol=2e-3)
        with self.assertRaisesRegex(RuntimeError, "attn_bias data pointer"):
            torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, mask, False)

    @onlyCUDA
    @unittest.skipIf(TEST_WITH_ROCM, "Flash and cuDNN attention alignment checks are CUDA-only")
    # Flash already copies a stride-misaligned grad_out when transposing it to BSHD.
    @parametrize("backend,layout", [
        (SDPBackend.FLASH_ATTENTION, "offset"),
        (SDPBackend.CUDNN_ATTENTION, "offset"),
        (SDPBackend.CUDNN_ATTENTION, "stride"),
    ])
    @decorateIf(
        unittest.skip('Flash attention is not supported'),
        lambda p: p["backend"] == SDPBackend.FLASH_ATTENTION and not PLATFORM_SUPPORTS_FLASH_ATTENTION,
    )
    @decorateIf(
        unittest.skip('cuDNN attention is not supported'),
        lambda p: p["backend"] == SDPBackend.CUDNN_ATTENTION and not PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    )
    def test_fused_attention_misaligned_grad_out(self, device, backend, layout):
        self._skip_if_fused_backend_unsupported(backend)
        B, H, S, D = 2, 2, 64, 64
        make_tensor = partial(torch.randn, B, H, S, D, dtype=torch.float16, device=device, requires_grad=True)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        # Autograd can produce misaligned gradient views, e.g. from cat backward.
        grad_out = self._make_misaligned(layout, B, H, S, D, device)

        with sdpa_kernel(backends=[backend]):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        actual = torch.autograd.grad(out, (q, k, v), grad_out, retain_graph=True)
        expected = torch.autograd.grad(out, (q, k, v), grad_out.contiguous().clone())
        self.assertEqual(actual, expected, atol=2e-3, rtol=2e-3)

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support fused SDPA or pre-SM80 hardware")
    def test_flash_fail_fp32(self, device):
        dtype = torch.float
        size = SdpaShape(16, 16, 32, 32)
        make_tensor = partial(torch.rand, size, device=device, dtype=dtype)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, "Expected query, key and value to all be of dtype: {Half, BFloat16}"):
                self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False))

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support SDPA or pre-SM80 hardware")
    def test_flash_autocast_fp32_float16(self, device):
        dtype = torch.float
        size = SdpaShape(16, 16, 32, 32)
        make_tensor = partial(torch.rand, size, device=device, dtype=dtype)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16):
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                _ = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False)

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support SDPA or pre-SM80 hardware")
    def test_flash_autocast_fp32_bfloat16(self, device):
        dtype = torch.float
        size = SdpaShape(16, 16, 32, 32)
        make_tensor = partial(torch.rand, size, device=device, dtype=dtype)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                _ = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False)

    # Note: do not truncate the list according to platforms. These tests should always raise errors.
    @parametrize("kernel", [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    def test_invalid_inputs_different_datatypes(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # Different datatypes
            shape = (1, 4, 8, 16)
            query = torch.randn(shape, dtype=torch.float32, device=device)
            key = torch.randn(shape, dtype=torch.float16, device=device)
            value = torch.randn(shape, dtype=torch.float16, device=device)
            self.assertRaises(RuntimeError, lambda: F.scaled_dot_product_attention(query, key, value))

    @onlyAccelerator
    @parametrize("kernel", [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    def test_invalid_inputs_different_devices(self, device, kernel: SDPBackend):
        # Different devices
        shape = (1, 4, 8, 16)
        query = torch.randn(shape, dtype=torch.float32, device=device)
        key = torch.randn(shape, dtype=torch.float16, device='cpu')
        value = torch.randn(shape, dtype=torch.float16, device='cpu')
        self.assertRaises(RuntimeError, lambda: F.scaled_dot_product_attention(query, key, value))

    @parametrize("kernel", [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    def test_invalid_inputs_1_dimensional_inputs(self, device, kernel: SDPBackend):
        with sdpa_kernel(backends=[kernel]):
            # 1 dimensional input
            shape = (1, 4)
            query = torch.randn(4, dtype=torch.float16, device=device)
            key = torch.randn(shape, dtype=torch.float16, device=device)
            value = torch.randn(shape, dtype=torch.float16, device=device)
            self.assertRaises(RuntimeError, lambda: F.scaled_dot_product_attention(query, key, value))

    @skipIfCppFakeTensor("no nested tensor support")
    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_fused_kernels_nested_broadcasting_error_cases(self, device):
        # one of k,v needs to be broadcasted and other has non consistent seq_len dim
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.float32)
        batch, num_heads, head_dim = 32, 8, 64
        seq_lens_q = torch.randint(low=1, high=32, size=(batch,)).tolist()
        seq_lens_v = torch.randint(low=1, high=32, size=(batch,)).tolist()

        q_shape = SdpaShape(batch, num_heads, seq_lens_q, head_dim)
        k_shape = SdpaShape(1, num_heads, 1, head_dim)
        v_shape = SdpaShape(batch, num_heads, seq_lens_v, head_dim)

        query = rand_nested_tensor(q_shape).transpose(1, 2)
        key = rand_nested_tensor(k_shape).transpose(1, 2)
        value = rand_nested_tensor(v_shape).transpose(1, 2)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

    @skipIfCppFakeTensor("no nested tensor support")
    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Fused SDPA was not built for this system")
    @skipIfXpu(msg="https://github.com/intel/torch-xpu-ops/issues/3126")
    def test_nested_fails_on_padding_head_dim(self, device):
        dtype = torch.bfloat16
        seq_len_list = [2, 4, 5, 6, 7]
        shape = SdpaShape(5, 8, seq_len_list, 57)
        make_tensor = partial(rand_sdpa_tensor, shape=shape, type="nested", device=device, dtype=dtype)
        q, k, v = make_tensor().transpose(1, 2), make_tensor().transpose(1, 2), make_tensor().transpose(1, 2)

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, "For NestedTensor inputs, Flash attention requires"):
                self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False))

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION or not isLessThanSM80Device,
                     "Current platform does not support fused SDPA or is an SM80+ device.")
    def test_mem_efficient_fail_bfloat16_less_than_sm80(self, device):
        dtype = torch.bfloat16
        size = SdpaShape(16, 16, 32, 32)
        make_tensor = partial(torch.rand, size, device=device, dtype=dtype)
        q, k, v = make_tensor(), make_tensor(), make_tensor()
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, "Expected query, key and value to all be of dtype: {Half, Float}"):
                self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, False))

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support flash attention")
    def test_flash_atteention_large_bf16_nan_values(self, device):
        query = torch.full((1, 1, 1, 64), 133120.0, dtype=torch.bfloat16, device=device)
        key = torch.full((1, 1, 1, 64), 133120.0, dtype=torch.bfloat16, device=device)
        value = torch.full((1, 1, 1, 64), 133120.0, dtype=torch.bfloat16, device=device)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(query, key, value)

        self.assertFalse(torch.isnan(out).any(), "Output should not contain NaNs!")

    @skipIfCppFakeTensor("no nested tensor support")
    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if
                 PLATFORM_SUPPORTS_FLASH_ATTENTION else [SDPBackend.EFFICIENT_ATTENTION])
    def test_fused_kernels_seq_len_0_inputs(self, device, fused_kernel):
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.float16)
        batch, num_heads, head_dim = 32, 16, 64
        seq_lens = torch.randint(low=1, high=32, size=(batch,))
        # make sure some seq_lens are 0
        num_zeros = 10
        indices = torch.randint(low=0, high=batch, size=(num_zeros,))
        seq_lens.scatter_(0, indices, 0)

        shape = SdpaShape(batch, num_heads, seq_lens.tolist(), head_dim)
        query = rand_nested_tensor(shape)
        key = rand_nested_tensor(shape)
        value = rand_nested_tensor(shape)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with sdpa_kernel(backends=[fused_kernel]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

    @skipIfCppFakeTensor("no nested tensor support")
    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Fused SDPA was not built for this system")
    @skipIfXpu(msg="https://github.com/intel/torch-xpu-ops/issues/3126")
    def test_fused_kernels_nested_broadcasting_requires_grad_failure(self, device):
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.float16, requires_grad=True)
        batch, num_heads, head_dim, head_dim_v = 32, 16, 64, 64
        seq_lens = torch.randint(low=1, high=32, size=(batch,)).tolist()
        q_shape = SdpaShape(1, num_heads, 1, head_dim)
        k_shape = SdpaShape(batch, num_heads, seq_lens, head_dim)
        v_shape = SdpaShape(batch, 1, seq_lens, head_dim_v)

        # create a dense query
        query = torch.randn(q_shape, device=device, dtype=torch.float16, requires_grad=True)
        key = rand_nested_tensor(k_shape)
        value = rand_nested_tensor(v_shape)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, "Both fused kernels do not support training with broadcasted NT inputs"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    torch.nn.functional.scaled_dot_product_attention(
                        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

    @onlyAccelerator
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support flash attention")
    def test_flash_attention_fail_with_non_square_causal_attention(self, device):
        dtype = torch.bfloat16
        q_shape = SdpaShape(1, 1, 8, 16)
        kv_shape = SdpaShape(1, 1, 12, 16)
        make_q = partial(torch.rand, q_shape, device=device, dtype=dtype)
        make_kv = partial(torch.rand, kv_shape, device=device, dtype=dtype)
        q, k, v = make_q(), make_kv(), make_kv()
        warning_str = "Flash attention does not support the is_causal flag when seqlen_q != seqlen_k."
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, warning_str):
                self.assertRaises(RuntimeError, lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, None, 0.0, is_causal=True))

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    def test_mem_eff_attention_fail_with_batch_size_geq_65536(self, device):
        batch_size = 2**16
        query = torch.rand([batch_size, 2, 2, 8], device=device, dtype=torch.float16, requires_grad=True)
        key = torch.rand([batch_size, 2, 2, 8], device=device, dtype=torch.float16, requires_grad=True)
        value = torch.rand([batch_size, 2, 2, 8], device=device, dtype=torch.float16, requires_grad=True)
        q_cpu, k_cpu, v_cpu = (query.detach().cpu().requires_grad_(True),
                               key.detach().cpu().requires_grad_(True),
                               value.detach().cpu().requires_grad_(True))
        with sdpa_kernel(backends=SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(query, key, value)
        out_cpu = F.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu)
        grad_out = torch.rand_like(out)
        out.backward(grad_out)
        out_cpu.backward(grad_out.cpu())

        self.assertEqual(out, out_cpu, atol=2e-3, rtol=1e-4)
        self.assertEqual(query.grad, q_cpu.grad, atol=2e-3, rtol=1e-4)
        self.assertEqual(key.grad, k_cpu.grad, atol=2e-3, rtol=1e-4)
        self.assertEqual(value.grad, v_cpu.grad, atol=2e-3, rtol=1e-4)

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    @unittest.skipIf(not TEST_WITH_ROCM or not PLATFORM_SUPPORTS_CK_SDPA,
                     "CUDA and AOTriton chunk launches without splitting the RNG state")
    @setSdpaBackendsToDefaultFinally
    def test_mem_eff_attention_fail_with_batch_size_geq_65536_error(self, device):
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if torch.backends.cuda.preferred_rocm_fa_library() != torch._C._ROCmFABackend.Ck:
            self.skipTest("CK SDPA backend not available")
        query = torch.rand([2**16, 2, 2, 8], device=device, dtype=torch.float16)
        key = torch.rand([2**16, 2, 2, 8], device=device, dtype=torch.float16)
        value = torch.rand([2**16, 2, 2, 8], device=device, dtype=torch.float16)
        error_str = (r"Efficient attention cannot produce valid seed and offset outputs when "
                     r"the batch size exceeds \(65535\)\.")
        with self.assertRaisesRegex(RuntimeError, error_str):
            torch._scaled_dot_product_efficient_attention(query, key, value,
                                                          attn_bias=None, compute_log_sumexp=True,
                                                          dropout_p=0.01)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("batch,heads,kv_heads,with_bias,dropout_p,backend", [
        (65536, 2, 2, False, 0.0, None),
        (2, 65536, 65536, False, 0.0, None),
        (65536, 1, 1, True, 0.2, SDPBackend.EFFICIENT_ATTENTION),
        (2, 65536, 65536, True, 0.2, SDPBackend.EFFICIENT_ATTENTION),
        # gfx12+ caps grid.y/z at 65536, so these exercise its chunked dropout.
        (65537, 1, 1, True, 0.2, SDPBackend.EFFICIENT_ATTENTION),
        (2, 65537, 65537, True, 0.2, SDPBackend.EFFICIENT_ATTENTION),
        (1, 65538, 32769, False, 0.0, SDPBackend.EFFICIENT_ATTENTION),
        (1, 131071, 1, False, 0.0, SDPBackend.EFFICIENT_ATTENTION),
    ])
    @tf32_off()
    @decorateIf(
        unittest.skip('bfloat16 requires SM80 or later'),
        lambda p: p['dtype'] == torch.bfloat16 and (not PLATFORM_SUPPORTS_BF16),
    )
    def test_sdpa_large_batch_or_heads(self, device, dtype, batch, heads, kv_heads, with_bias, dropout_p, backend):
        if dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bfloat16 requires SM80 or later")
        if TEST_WITH_ROCM and dtype == torch.float32 and heads // kv_heads > 65536:
            # Also fails on gfx942, where nothing is chunked.
            self.skipTest("AOTriton's fp32 dK accumulation over one huge GQA group exceeds the tolerance")
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        seq_len, head_dim = 4, 8
        query = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        key = torch.randn(batch, kv_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        value = torch.randn_like(key, requires_grad=True)
        inputs = (query, key, value)
        if with_bias:
            bias = torch.randn(batch, heads, seq_len, seq_len, device=device, dtype=dtype, requires_grad=True)
            inputs += (bias,)
        grad_out = torch.randn_like(query)
        is_causal = kv_heads == 1 and heads > 1
        dropout_mask = None
        if dropout_p:
            # Flatten batch/heads so the test-only mask generator's grid.y fits.
            mask = torch.empty(batch * heads, 1, seq_len, seq_len, device=device)
            torch._fill_mem_eff_dropout_mask_(mask, dropout_p, 42, 0)
            # On ROCm the mask holds 0.5 for kept elements and -0.5 otherwise.
            dropout_mask = (mask > (0.0 if TEST_WITH_ROCM else dropout_p)).view(batch, heads, seq_len, seq_len)

        def reference(ref_dtype):
            ref_inputs = tuple(t.detach().to(ref_dtype).requires_grad_() for t in inputs)
            out = torch.ops.aten._scaled_dot_product_attention_math(
                *ref_inputs, dropout_p=dropout_p, dropout_mask=dropout_mask,
                is_causal=is_causal, enable_gqa=True)[0]
            grads = torch.autograd.grad(out, ref_inputs, grad_out.to(ref_dtype))
            return (out, *grads)

        golden = reference(torch.float64)
        low_precision = reference(dtype)
        torch.manual_seed(42)
        with sdpa_kernel(backend) if backend is not None else contextlib.nullcontext():
            out = F.scaled_dot_product_attention(
                *inputs, dropout_p=dropout_p, is_causal=is_causal, enable_gqa=True)
        grads = torch.autograd.grad(out, inputs, grad_out)
        actual = (out, *grads)
        for tensor in actual:
            self.assertTrue(torch.isfinite(tensor).all())
        check_out_and_grad(*zip(golden, low_precision, actual))

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support Flash Attention")
    @unittest.skipIf(TEST_WITH_ROCM and not GFX12OrLater, "Only gfx12+ limits grid.y/z on ROCm")
    @parametrize("batch,heads", [(LARGE_GRID_SIZE, 1), (1, LARGE_GRID_SIZE)])
    def test_flash_attention_rejects_large_grid(self, device, batch, heads):
        query = torch.randn(batch, heads, 4, 8, device=device, dtype=torch.float16)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            with self.assertWarnsRegex(UserWarning, "Flash attention does not support batch size or num_heads"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    F.scaled_dot_product_attention(query, query, query)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    @setSdpaBackendsToDefaultFinally
    @parametrize("batch,heads", [(LARGE_GRID_SIZE, 1), (1, LARGE_GRID_SIZE)])
    @tf32_off()
    def test_mem_eff_attention_large_grid_dropout_cuda_graph(self, device, batch, heads):
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        seq_len, head_dim, dropout_p = 4, 8, 0.3
        q, k, v = (torch.randn(batch, heads, seq_len, head_dim, device=device) for _ in range(3))

        def run():
            return torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, False, dropout_p)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            # Consume RNG first so attention runs at a non-zero intragraph Philox offset.
            torch.rand(1, device=device)
            out, _, seed, offset = run()
        # Each replay draws fresh RNG; the reported seed/offset must reproduce every chunk's mask.
        replay_offsets = []
        for _ in range(2):
            g.replay()
            replay_offsets.append(offset.item())
            mask = torch.empty(batch * heads, 1, seq_len, seq_len, device=device)
            torch._fill_mem_eff_dropout_mask_(mask, dropout_p, seed.item(), offset.item())
            dropout_mask = (mask > (0.0 if TEST_WITH_ROCM else dropout_p)).view(batch, heads, seq_len, seq_len)
            expected = torch.ops.aten._scaled_dot_product_attention_math(
                q, k, v, dropout_p=dropout_p, dropout_mask=dropout_mask)[0]
            self.assertEqual(out, expected, atol=1e-4, rtol=1e-4)
        self.assertNotEqual(replay_offsets[0], replay_offsets[1])

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    def test_mem_eff_attention_backward_requires_bias_when_bias_grad(self, device):
        q = torch.rand(2, 8, 256, 64, device=device, dtype=torch.float16, requires_grad=True)
        k = torch.rand(2, 8, 256, 64, device=device, dtype=torch.float16, requires_grad=True)
        v = torch.rand(2, 8, 256, 64, device=device, dtype=torch.float16, requires_grad=True)
        out, lse, philox_seed, philox_offset = torch.ops.aten._scaled_dot_product_efficient_attention.default(
            q, k, v, None, True
        )
        grad_out = torch.rand_like(out)
        error_str = "bias_requires_grad is true but no bias was provided"
        with self.assertRaisesRegex(RuntimeError, error_str):
            torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(
                grad_out,
                q,
                k,
                v,
                None,
                out,
                lse,
                philox_seed,
                philox_offset,
                0.0,
                (True, True, True, True),
                False,
                scale=None,
            )

    @largeTensorTest("15GB", "cuda")
    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    def test_mem_eff_attention_large_seq_len_uniform_attention(self):
        device = torch.device("cuda")
        dtype = torch.bfloat16

        num_queries = 49999
        num_heads = 2
        feature_dim = 16

        # Q and K are all zeros -> uniform attention
        query = torch.zeros(1, num_heads, num_queries, feature_dim, device=device, dtype=dtype, requires_grad=True)
        key = torch.zeros(1, num_heads, num_queries, feature_dim, device=device, dtype=dtype, requires_grad=True)
        value = torch.ones(1, num_heads, num_queries, feature_dim, device=device, dtype=dtype, requires_grad=True)
        mask = torch.ones((num_queries, num_queries), dtype=torch.bool, device=device)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            output = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
            )
            expected = torch.ones_like(output)
            grad_output = torch.ones_like(output)
            output.backward(grad_output)

            self.assertTrue(torch.allclose(output, expected))
            self.assertTrue(torch.allclose(query.grad, torch.zeros_like(query)))
            self.assertTrue(torch.allclose(key.grad, torch.zeros_like(key)))
            # For value, since each input position contributed 1/num_queries to each output, the grad should sum accordingly
            # for all ones grad_output, each value position receives grad of 1 (because sum of all softmax weights per row is 1)
            self.assertTrue(torch.allclose(value.grad, torch.ones_like(value)))

    @largeTensorTest("12GB", "cuda")
    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    def test_mem_eff_attention_large_seq_len_attn_mask_index_overflow(self):
        # When an attn_mask is given and seq_len**2 > 2**32, the kernel used to
        # compute the per-row mask offset (query_start * bias_strideM) in
        # 32-bit arithmetic, which wraps around and silently corrupts the
        # output of all rows past 2**32 // seq_len.
        device = torch.device("cuda")
        dtype = torch.bfloat16

        seq_len = 66000  # seq_len**2 > 2**32
        head_dim = 16
        torch.manual_seed(0)
        make_tensor = partial(
            torch.randn, 1, 1, seq_len, head_dim, device=device, dtype=dtype
        )
        query, key, value = make_tensor() * 0.1, make_tensor() * 0.1, make_tensor()

        # additive causal mask: 0 on/below the diagonal, -inf above
        attn_mask = torch.full(
            (seq_len, seq_len), float("-inf"), device=device, dtype=dtype
        ).triu_(1)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            ref = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=True
            )
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask
            )
        # before the fix, all rows past 2**32 // seq_len were garbage
        self.assertEqual(out, ref, atol=5e-3, rtol=5e-3)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    @unittest.skipIf(TEST_WITH_ROCM, "The stride check is in the CUDA CUTLASS backward")
    @parametrize("name", ["query", "key", "value"])
    def test_mem_eff_attention_backward_rejects_int32_overflowing_stride(self, name):
        # The backward kernel takes 32-bit row strides; larger ones used to
        # wrap and read out of bounds. A length-1 sequence keeps the stride
        # without the storage.
        make_tensor = partial(torch.randn, 1, 1, 1, 64, device="cuda")
        inputs = {"query": make_tensor(), "key": make_tensor(), "value": make_tensor()}
        out, lse, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(*inputs.values(), None, None, None, 1, 1, 0.0, 0, True)
        inputs[name] = inputs[name].as_strided((1, 1, 1, 64), (0, 2**31, 64, 1))
        with self.assertRaisesRegex(RuntimeError, f"{name}.stride\\(1\\) overflows int32"):
            torch.ops.aten._efficient_attention_backward(
                torch.randn_like(out), *inputs.values(), None, out, None, None, 1, 1, lse, 0.0, seed, offset, 0, False
            )


def _get_block_size_n(device, head_dim, is_dropout, is_causal):
    # This should match the block sizes in the CUDA kernel
    if head_dim > 256:
        raise AssertionError(f"head_dim should be <= 256, got {head_dim}")
    major, minor = torch.cuda.get_device_capability(device)
    is_sm8x = major == 8 and minor > 0  # Only include sm86 and sm89, exclude sm80 (A100)
    if head_dim <= 32:
        return 128
    if head_dim <= 64:
        return 128 if not is_dropout else 64
    elif head_dim <= 96:
        return 64
    elif head_dim <= 128:
        if is_sm8x:
            return 64 if (not is_dropout and is_causal) else 32
        else:
            return 64 if not is_dropout else 32
    elif head_dim <= 160:
        if is_sm8x:
            return 64
        else:
            return 32
    elif head_dim <= 192:
        return 64
    elif head_dim <= 224:
        return 64
    elif head_dim <= 256:
        return 64


def pad_last_dim(input_tensor, alignment_size, slice: bool = False):
    last_dim_size = input_tensor.size(-1)
    if (last_dim_size % alignment_size == 0):
        return input_tensor, last_dim_size
    pad_count = alignment_size - (last_dim_size % alignment_size)
    padded_tensor = F.pad(input_tensor, (0, pad_count))
    if slice:
        return padded_tensor[..., :last_dim_size], last_dim_size
    return padded_tensor, last_dim_size


class TestSDPAGeneric(NNTestCase):
    """ Used to test generic functionality of scaled_dot_product_attention
    Summary:
        If you are adding a new test to this class, make sure that it runs
        for both cpu and cuda. If you're test is only applicable to cuda,
        add it to TestSDPAAccelerator.
    """
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    @parametrize("ref_dtype", [None, torch.float16, torch.float32, torch.float64])
    @parametrize("layout", ["contiguous", "transposed", "sliced"])
    @parametrize("requires_grad", [False, True])
    def test_query_key_value_clones(self, device, dtype, ref_dtype, layout, requires_grad):
        if torch.device(device).type in ("mps", "mtia") and torch.float64 in (dtype, ref_dtype):
            self.skipTest("Double precision is not supported on this device")
        tensor = torch.arange(24, device=device, dtype=dtype).reshape(4, 6)
        if layout == "transposed":
            tensor = tensor.transpose(0, 1)
        elif layout == "sliced":
            tensor = tensor[:, ::2]
        inputs = [tensor.detach().requires_grad_(flag) for flag in (requires_grad, False, requires_grad)]
        expected = tensor.detach().clone().to(ref_dtype or dtype)
        clones = query_key_value_clones(*inputs, dtype=ref_dtype)
        self.assertEqual(len({clone.data_ptr() for clone in clones}), 3)
        for original, clone in zip(inputs, clones):
            self.assertEqual(clone, expected)
            self.assertEqual(clone.dtype, ref_dtype or dtype)
            self.assertEqual(clone.device, original.device)
            self.assertEqual(clone.requires_grad, original.requires_grad)
            self.assertTrue(clone.is_leaf)
            self.assertIsNone(clone.grad_fn)
            self.assertNotEqual(clone.data_ptr(), original.data_ptr())
            if clone.requires_grad:
                clone.sum().backward()
                self.assertEqual(clone.grad, torch.ones_like(clone))
                self.assertIsNone(original.grad)
        with torch.no_grad():
            tensor.zero_()
        for clone in clones:
            self.assertEqual(clone, expected)

    @expectedFailureMPS  # No double support
    @parametrize("contiguous_inputs", [True, False])
    def test_sdp_math_gradcheck(self, device, contiguous_inputs: bool):

        batch_size, seq_len, num_heads, head_dim = 4, 4, 2, 16
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device,
                              dtype=torch.float64, requires_grad=True, packed=True)

        qkv = make_tensor(shape)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if contiguous_inputs:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            if not gradcheck(lambda *args, **kwargs:
                             wrapper_set_seed(torch.nn.functional.scaled_dot_product_attention, *args, **kwargs),
                             (query, key, value, None, 0.0, False)
                             ):
                raise AssertionError("gradcheck failed for scaled_dot_product_attention")

    @parametrize("kernel", [SDPBackend.MATH])
    def test_scaled_dot_product_attention_math_with_negative_scale(self, device, kernel: SDPBackend):
        # https://github.com/pytorch/pytorch/issues/105190.
        def ref(x):
            v1 = torch.matmul(x, x.transpose(-1, -2))
            v2 = v1 / -0.0001
            v3 = v2.softmax(dim=-1)
            v4 = torch.matmul(v3, x)
            return v4

        x = torch.randn(1, 3, 64, 64, device=device)
        ref_result = ref(x)
        with sdpa_kernel(backends=[kernel]):
            sdp_math = torch.nn.functional.scaled_dot_product_attention(x, x, x, scale=-1.0 / 0.0001)
        self.assertEqual(ref_result, sdp_math)

    def test_scaled_dot_product_attention_fp16_overflow(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/160841
        x = torch.full((1, 32, 23, 80), 256.0, dtype=torch.half, device=device)
        y = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        self.assertFalse(y.isnan().any().item())

    @parametrize(
        "q_shape,k_shape,v_shape",
        [
            # B=0: no batches, output is empty
            ((0, 4, 10, 64), (0, 4, 10, 64), (0, 4, 10, 32)),
            # H=0: no heads, output is empty
            ((2, 0, 10, 64), (2, 0, 10, 64), (2, 0, 10, 32)),
            # L_q=0: no query positions, output is empty
            ((2, 4, 0, 64), (2, 4, 10, 64), (2, 4, 10, 32)),
            # L_k=0: softmax over empty set, undefined
            ((2, 4, 10, 64), (2, 4, 0, 64), (2, 4, 0, 32)),
            # head_dim_v=0: output last dim is 0
            ((2, 4, 10, 64), (2, 4, 10, 64), (2, 4, 10, 0)),
            # all zero
            ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ],
    )
    def test_sdpa_zero_output(self, device, q_shape, k_shape, v_shape):
        q = torch.randn(*q_shape, device=device, requires_grad=True)
        k = torch.randn(*k_shape, device=device, requires_grad=True)
        v = torch.randn(*v_shape, device=device, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v)
        expected_shape = list(q_shape)
        expected_shape[-1] = v_shape[-1]
        self.assertEqual(out.shape, tuple(expected_shape))
        self.assertEqual(out, torch.zeros(expected_shape, device=device))
        out.sum().backward()
        self.assertEqual(q.grad.shape, q.shape)
        self.assertEqual(k.grad.shape, k.shape)
        self.assertEqual(v.grad.shape, v.shape)

    @parametrize("value_dim", [1, 8])
    @parametrize("scale", [None, 1.0])
    def test_sdpa_zero_qk_head_dim_matches_eager_attention(self, device, value_dim, scale):
        torch.manual_seed(0)
        query = torch.empty((1, 16, 16, 0), device=device, requires_grad=True)
        key = torch.empty((1, 16, 16, 0), device=device, requires_grad=True)
        value = torch.randn((1, 16, 16, value_dim), device=device, requires_grad=True)
        grad_output = torch.randn((1, 16, 16, value_dim), device=device)

        actual = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, scale=scale)
        actual.backward(grad_output)
        actual_query_grad = query.grad.detach().clone()
        actual_key_grad = key.grad.detach().clone()
        actual_value_grad = value.grad.detach().clone()

        query_ref = query.detach().clone().requires_grad_()
        key_ref = key.detach().clone().requires_grad_()
        value_ref = value.detach().clone().requires_grad_()
        scores = torch.matmul(query_ref, key_ref.transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query_ref.dtype)
        expected = torch.matmul(probs, value_ref)
        expected.backward(grad_output)

        self.assertEqual(actual, expected)
        self.assertEqual(actual_query_grad, query_ref.grad)
        self.assertEqual(actual_key_grad, key_ref.grad)
        self.assertEqual(actual_value_grad, value_ref.grad)

    def test_sdpa_output_shape_uses_value_head_dim(self, device):
        # Regression test for https://github.com/pytorch/pytorch/issues/176767
        test_cases = [
            ((1, 16, 32), (1, 16, 32), (1, 16, 24)),
            ((1, 1, 16, 32), (1, 1, 16, 32), (1, 1, 16, 24)),
            ((2, 3, 1, 16, 32), (2, 3, 1, 16, 32), (2, 3, 1, 16, 24)),
        ]

        for q_shape, k_shape, v_shape in test_cases:
            q = torch.randn(*q_shape, device=device, dtype=torch.float32)
            k = torch.randn(*k_shape, device=device, dtype=torch.float32)
            v = torch.randn(*v_shape, device=device, dtype=torch.float32)

            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v)

            expected_shape = list(q_shape)
            expected_shape[-1] = v_shape[-1]
            self.assertEqual(actual.shape, torch.Size(expected_shape))

    @parametrize(
        "q_shape,kv_shape",
        [
            ((1, 4, 4, 64), (2, 4, 16, 64)),
            ((1, 4, 4, 64), (2, 4, 1024, 64)),
            ((1, 4, 32, 64), (2, 4, 32, 64)),
            ((1, 4, 4, 8), (2, 4, 16, 8)),
            ((4, 4, 64), (2, 4, 16, 64)),
            ((2, 1, 4, 4, 64), (1, 3, 4, 16, 64)),
        ],
    )
    @parametrize("use_mask", [False, True])
    def test_sdpa_math_broadcast_batch_dims(self, device, q_shape, kv_shape, use_mask):
        q = torch.randn(q_shape, device=device)
        k = torch.randn(kv_shape, device=device)
        v = torch.randn(kv_shape, device=device)
        mask = torch.randn(*q_shape[:-1], kv_shape[-2], device=device) if use_mask else None
        batch_shape = torch.broadcast_shapes(q_shape[:-3], kv_shape[:-3])
        expanded = [t.expand(*batch_shape, *t.shape[-3:]).contiguous() for t in (q, k, v)]
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            actual = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            expected = F.scaled_dot_product_attention(*expanded, attn_mask=mask)
            with FakeTensorMode() as mode:
                fake = F.scaled_dot_product_attention(*map(mode.from_tensor, (q, k, v)))
        self.assertEqual(actual, expected)
        self.assertEqual(fake.shape, expected.shape)

    def test_sdpa_export_unbacked_attn_mask(self, device):
        """SDPA backend selection should not crash on unbacked symbolic mask shapes."""

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = 4
                self.head_dim = 8
                self.hidden_size = self.num_heads * self.head_dim
                # 3 * 12 * 12 = 432
                self.proj_q = nn.Linear(432, self.hidden_size)
                self.proj_k = nn.Linear(432, self.hidden_size)
                self.proj_v = nn.Linear(432, self.hidden_size)

            def forward(self, x):
                keep = x.sum(dim=(-1, -2, -3)) != 0  # x: [B, 3, 12, 12]
                x = x[keep]  # [u0, 3, 12, 12].
                flat = x.flatten(1)  # [u0, 432]
                q = self.proj_q(flat).view(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
                k = self.proj_k(flat).view(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
                v = self.proj_v(flat).view(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
                attn_mask = torch.ones(
                    (x.shape[0], 1, 1, 1), dtype=torch.bool, device=x.device
                )
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
                )

        model = Model().eval().to(device)
        x = torch.randn(4, 3, 12, 12, device=device)
        x[0].zero_()

        # Should not crash during export with unbacked symbolic mask batch dim
        torch.export.export(model, args=(x,))

    @onlyOn(("cpu", "cuda", "xpu"))
    def test_sdpa_export_repeat_interleave_unbacked_head_dim(self, device):
        device_type = torch.device(device).type

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_heads = 2

            def prepare_qkv(self, query, key, value):
                query = query.unflatten(2, (self.num_heads, -1)).transpose(1, 2)
                key = key.unflatten(2, (self.num_heads, -1)).transpose(1, 2)
                value = value.unflatten(2, (self.num_heads, -1)).transpose(1, 2)

                query_head_dim = torch.tensor(query.size(3), device=query.device)
                key_head_dim = torch.tensor(key.size(3), device=key.device)
                value_head_dim = torch.tensor(value.size(3), device=value.device)
                key = key.repeat_interleave(query_head_dim // key_head_dim, dim=3)
                value = value.repeat_interleave(
                    query_head_dim // value_head_dim, dim=3
                )
                return query, key, value

            def forward(self, query, key, value):
                query, key, value = self.prepare_qkv(query, key, value)
                out = F.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0, is_causal=False
                )
                return out.transpose(1, 2).flatten(2, 3).type_as(query)

        # XPU Flash checks support bf16/fp16 only; other selectors reach the
        # relevant shape checks with fp32 on CPU and CUDA.
        dtype = torch.bfloat16 if device_type == "xpu" else torch.float32
        model = Model().eval().to(device=device, dtype=dtype)
        query = torch.randn(1, 3, 16, device=device, dtype=dtype)
        key = torch.randn(1, 3, 16, device=device, dtype=dtype)
        value = torch.randn(1, 3, 16, device=device, dtype=dtype)
        seq_len = torch.export.Dim("seq_len", min=1, max=16)

        ep = torch.export.export(
            model,
            args=(query, key, value),
            dynamic_shapes=({1: seq_len}, {1: seq_len}, {1: seq_len}),
            # Match the issue's non-strict FakeTensor export path.
            strict=False,
        )

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            self.assertEqual(
                ep.module()(query, key, value),
                model(query, key, value),
            )

        prepare_qkv_graph = make_fx(
            lambda query, key, value: model.prepare_qkv(query, key, value),
            tracing_mode="symbolic",
        )(query, key, value)
        self.assertEqual(
            sum(
                node.target is torch.ops.aten.repeat_interleave.Tensor
                for node in prepare_qkv_graph.graph.nodes
            ),
            2,
        )
        prepared_qkv = next(
            node
            for node in prepare_qkv_graph.graph.nodes
            if node.op == "output"
        ).args[0]
        self.assertTrue(
            all(
                free_unbacked_symbols(node.meta["val"].shape[-1])
                for node in prepared_qkv[1:]
            ),
            msg="both repeat_interleave calls should produce unbacked head dimensions",
        )

        fused_backends = {
            "cpu": [SDPBackend.FLASH_ATTENTION],
            "cuda": [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
            ],
            "xpu": [
                SDPBackend.OVERRIDEABLE,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
            ],
        }[device_type]
        with sdpa_kernel(fused_backends, set_priority=True):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                torch.export.export(
                    model,
                    args=(query, key, value),
                    dynamic_shapes=({1: seq_len}, {1: seq_len}, {1: seq_len}),
                    strict=False,
                )

    @onlyOn(("cpu", "cuda", "xpu"))
    def test_sdpa_export_repeat_interleave_unbacked_num_heads(self, device):
        device_type = torch.device(device).type

        class Model(nn.Module):
            def __init__(self, enable_gqa=False):
                super().__init__()
                self.enable_gqa = enable_gqa

            def prepare_qkv(self, query, key, value):
                query_num_heads = torch.tensor(query.size(1), device=query.device)
                key_num_heads = torch.tensor(key.size(1), device=key.device)
                value_num_heads = torch.tensor(value.size(1), device=value.device)
                key = key.repeat_interleave(
                    query_num_heads // key_num_heads, dim=1
                )
                value = value.repeat_interleave(
                    query_num_heads // value_num_heads, dim=1
                )
                return query, key, value

            def forward(self, query, key, value):
                query, key, value = self.prepare_qkv(query, key, value)
                return F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    dropout_p=0.0,
                    is_causal=False,
                    enable_gqa=self.enable_gqa,
                )

        dtype = torch.bfloat16 if device_type == "xpu" else torch.float32
        model = Model().eval().to(device=device, dtype=dtype)
        query = torch.randn(1, 4, 3, 4, device=device, dtype=dtype)
        key = torch.randn(1, 2, 3, 4, device=device, dtype=dtype)
        value = torch.randn(1, 2, 3, 4, device=device, dtype=dtype)

        ep = torch.export.export(
            model,
            args=(query, key, value),
            # Match the issue's non-strict FakeTensor export path.
            strict=False,
        )

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            self.assertEqual(
                ep.module()(query, key, value),
                model(query, key, value),
            )

        gqa_model = Model(enable_gqa=True).eval().to(device=device, dtype=dtype)
        gqa_ep = torch.export.export(
            gqa_model,
            args=(query, key, value),
            # Match the issue's non-strict FakeTensor export path.
            strict=False,
        )
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            self.assertEqual(
                gqa_ep.module()(query, key, value),
                gqa_model(query, key, value),
            )

        prepare_qkv_graph = make_fx(
            lambda query, key, value: model.prepare_qkv(query, key, value),
            tracing_mode="symbolic",
        )(query, key, value)
        self.assertEqual(
            sum(
                node.target is torch.ops.aten.repeat_interleave.Tensor
                for node in prepare_qkv_graph.graph.nodes
            ),
            2,
        )
        prepared_qkv = next(
            node
            for node in prepare_qkv_graph.graph.nodes
            if node.op == "output"
        ).args[0]
        self.assertTrue(
            all(
                free_unbacked_symbols(node.meta["val"].shape[1])
                for node in prepared_qkv[1:]
            ),
            msg="both repeat_interleave calls should produce unbacked num_heads",
        )

        fused_backends = {
            "cpu": [SDPBackend.FLASH_ATTENTION],
            "cuda": [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
            ],
            "xpu": [
                SDPBackend.OVERRIDEABLE,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
            ],
        }[device_type]
        for enable_gqa in (False, True):
            with self.subTest(enable_gqa=enable_gqa):
                fused_only_model = Model(enable_gqa=enable_gqa).eval().to(
                    device=device, dtype=dtype
                )
                with sdpa_kernel(fused_backends, set_priority=True):
                    with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                        torch.export.export(
                            fused_only_model,
                            args=(query, key, value),
                            strict=False,
                        )

    @onlyOn(("cuda", "xpu"))
    @skipCUDAIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "CUDA Flash Attention is not supported",
    )
    @skipXPUIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU,
        "XPU Flash Attention is not supported",
    )
    def test_sdpa_export_repeat_interleave_unbacked_causal_seq_len(self, device):
        class Model(nn.Module):
            def prepare_qkv(self, query, key, value):
                query_seq_len = torch.tensor(query.size(2), device=query.device)
                key_seq_len = torch.tensor(key.size(2), device=key.device)
                value_seq_len = torch.tensor(value.size(2), device=value.device)
                key = key.repeat_interleave(
                    query_seq_len // key_seq_len, dim=2
                )
                value = value.repeat_interleave(
                    query_seq_len // value_seq_len, dim=2
                )
                # Let the selector prove that the unbacked sequence lengths
                # are nonzero before it reaches the causal equality check.
                torch._check(key.size(2) > 0)
                torch._check(value.size(2) > 0)
                return query, key, value

            def forward(self, query, key, value):
                query, key, value = self.prepare_qkv(query, key, value)
                return F.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0, is_causal=True
                )

        model = Model().eval().to(device=device, dtype=torch.bfloat16)
        query = torch.randn(1, 2, 4, 8, device=device, dtype=torch.bfloat16)
        key = torch.randn(1, 2, 2, 8, device=device, dtype=torch.bfloat16)
        value = torch.randn(1, 2, 2, 8, device=device, dtype=torch.bfloat16)

        with sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH], set_priority=True
        ):
            ep = torch.export.export(
                model,
                args=(query, key, value),
                # Match the issue's non-strict FakeTensor export path.
                strict=False,
            )

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            self.assertEqual(
                ep.module()(query, key, value),
                model(query, key, value),
            )

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            with self.assertWarnsRegex(
                UserWarning, "does not support the is_causal flag"
            ):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    torch.export.export(
                        model,
                        args=(query, key, value),
                        strict=False,
                    )


class TestSDPACPU(NNTestCase):
    """ Used to test CPU only functionality of scaled_dot_product_attention """
    hw_classification = HardwareClassification.CPU

    @decorateIf(
        skipIfCppFakeTensor("no nested tensor support"),
        lambda p: p["type"] == "nested",
    )
    @parametrize("type", ["dense", "nested"])
    @parametrize("dropout", [0.0, 0.7])
    @parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.half])
    @skipIfTorchDynamo()
    def test_fused_sdp_choice_cpu(self, device, type: str, dropout: float, dtype: torch.dtype):
        # Test that cpu and nestedtensor cpu return MATH backend
        make_tensor = partial(rand_sdpa_tensor, type=type, device=device, dtype=dtype)
        size = SdpaShape(2, 8, 128, 64)
        q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
        if type == "nested" \
                or dropout > 0.0 \
                or dtype not in [torch.float32, torch.float64, torch.bfloat16, torch.float16]:
            if torch._fused_sdp_choice(q, k, v, dropout_p=dropout) != SDPBackend.MATH.value:
                raise AssertionError("expected MATH backend")
        else:
            if torch._fused_sdp_choice(q, k, v, dropout_p=dropout) != SDPBackend.FLASH_ATTENTION.value:
                raise AssertionError("expected FLASH_ATTENTION backend")

    def test_fused_inputs_dim_3_cpu(self, device):
        size = (2, 3, 8)
        q = torch.randn(size, device=device)
        k = torch.randn(size, device=device)
        v = torch.randn(size, device=device)
        masks = (
            None,
            torch.randn(3, 3, device=device),
            torch.randn(2, 3, 3, device=device),
        )

        for attn_mask in masks:
            normalized_mask = attn_mask
            while normalized_mask is not None and normalized_mask.dim() < 4:
                normalized_mask = normalized_mask.unsqueeze(0)
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                self.assertEqual(
                    torch._fused_sdp_choice(q, k, v, attn_mask),
                    SDPBackend.FLASH_ATTENTION.value,
                )
                expected = F.scaled_dot_product_attention(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    normalized_mask,
                ).squeeze(0)
                actual = F.scaled_dot_product_attention(q, k, v, attn_mask)

            self.assertEqual(actual, expected)

    def _generate_fixed_qkv_helper(
        self,
        device,
        dtype,
        batch_size,
        q_n_head,
        kv_n_head,
        q_seq_len,
        kv_seq_len,
        head_dim
    ):
        torch.manual_seed(777)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=dtype, requires_grad=False)
        q_shape = SdpaShape(batch_size, q_n_head, q_seq_len, head_dim)
        kv_shape = SdpaShape(batch_size, kv_n_head, kv_seq_len, head_dim)
        q = make_tensor(q_shape).transpose(1, 2)
        k = make_tensor(kv_shape).transpose(1, 2)
        v = make_tensor(kv_shape).transpose(1, 2)
        return q, k, v

    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION])
    @parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
    @parametrize("batch_size", [2, 12])
    @parametrize("q_seq_len", [11, 514, 1030])
    @parametrize("kv_seq_len", [17, 514])
    @parametrize("n_head", [1, 3])
    @parametrize("head_dim", [8])
    @parametrize("mask_dim", [2, 4])
    @parametrize("bool_mask", [False, True])
    @parametrize("train", [True, False])
    @parametrize("casual", [True, False])
    @parametrize("set_attn_mask", [True, False])
    def test_scaled_dot_product_fused_attention_mask_vs_math_cpu(
        self,
        device,
        fused_kernel,
        dtype,
        batch_size,
        q_seq_len,
        kv_seq_len,
        n_head,
        head_dim,
        mask_dim,
        bool_mask,
        train,
        casual,
        set_attn_mask,
    ):
        tol = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)
        tol_grad = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol_grad = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol_grad = Tolerances(1e-1, 1e-1)
        if dtype is torch.float32:
            tol_grad = Tolerances(1.25e-5, 5.25e-6)
        for mask_shape in itertools.product(
            [q_seq_len, 1], [kv_seq_len, 1]
        ) if mask_dim == 2 else itertools.product(
            [batch_size, 1], [n_head, 1], [q_seq_len, 1], [kv_seq_len, 1]
        ):
            q, k, v = self._generate_fixed_qkv_helper(
                device, dtype, batch_size, n_head, n_head, q_seq_len, kv_seq_len, head_dim)
            q2, k2, v2 = self._generate_fixed_qkv_helper(
                device, dtype, batch_size, n_head, n_head, q_seq_len, kv_seq_len, head_dim)
            if train:
                q.requires_grad_(True)
                k.requires_grad_(True)
                v.requires_grad_(True)
                q2.requires_grad_(True)
                k2.requires_grad_(True)
                v2.requires_grad_(True)

            if set_attn_mask and not casual:
                if bool_mask:
                    attn_mask = torch.randint(0, 2, size=mask_shape, dtype=torch.bool, device=device)
                else:
                    attn_mask = torch.randn(mask_shape, dtype=dtype, device=device)
            else:
                attn_mask = None

            with sdpa_kernel(backends=[fused_kernel]):
                actual = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=casual)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                math_ref = torch.nn.functional.scaled_dot_product_attention(
                    q2, k2, v2, attn_mask=attn_mask, dropout_p=0.0, is_causal=casual)

            if dtype in [torch.bfloat16, torch.float16]:
                math_ref = math_ref.to(dtype)

            self.assertFalse(torch.isnan(math_ref).any())
            self.assertFalse(torch.isnan(actual).any())

            self.assertEqual(actual, math_ref, atol=tol.atol, rtol=tol.rtol)

            if train:
                actual.sum().backward()
                math_ref.sum().backward()

                grad_q_actual, grad_k_actual, grad_v_actual = q.grad, k.grad, v.grad
                grad_q_ref, grad_k_ref, grad_v_ref = q2.grad, k2.grad, v2.grad

                self.assertFalse(grad_q_actual is None)
                self.assertFalse(grad_k_actual is None)
                self.assertFalse(grad_v_actual is None)
                self.assertEqual(grad_q_actual, grad_q_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)
                self.assertEqual(grad_k_actual, grad_k_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)
                self.assertEqual(grad_v_actual, grad_v_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)

    def test_mqa_singleton_head_broadcast(self, device):
        """Singleton KV heads should select CPU flash attention without GQA."""
        query = torch.randn(2, 8, 16, 32, device=device)
        key = torch.randn(2, 1, 32, 32, device=device)
        value = torch.randn(2, 1, 32, 32, device=device)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = scaled_dot_product_attention(query, key, value)
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            actual = scaled_dot_product_attention(query, key, value)

        self.assertEqual(actual, expected)

    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION])
    @parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
    @parametrize("n_heads", [[65, 5], [16, 4], [27, 1], [5, 1]])
    @parametrize("train", [False, True])
    def test_scaled_dot_product_fused_attention_gqa_vs_math_cpu(
        self,
        device,
        fused_kernel,
        dtype,
        n_heads,
        train,
    ):
        tol = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)
        tol_grad = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol_grad = Tolerances(1e-1, 1e-1)
        if dtype is torch.float16:
            tol_grad = Tolerances(1e-1, 1e-1)
        q_n_head, kv_n_head = n_heads
        batch_size, q_seq_len, kv_seq_len, head_dim = 12, 17, 100, 8

        q, k, v = self._generate_fixed_qkv_helper(
            device, dtype, batch_size, q_n_head, kv_n_head, q_seq_len, kv_seq_len, head_dim)
        q2, k2, v2 = self._generate_fixed_qkv_helper(
            device, dtype, batch_size, q_n_head, kv_n_head, q_seq_len, kv_seq_len, head_dim)
        if train:
            q.requires_grad_(True)
            k.requires_grad_(True)
            v.requires_grad_(True)
            q2.requires_grad_(True)
            k2.requires_grad_(True)
            v2.requires_grad_(True)

        mask_shape = [batch_size, q_n_head, q_seq_len, kv_seq_len]
        attn_mask = torch.randn(mask_shape, dtype=dtype, device=device)

        with sdpa_kernel(backends=[fused_kernel]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, enable_gqa=True)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                q2, k2, v2, attn_mask=attn_mask, dropout_p=0.0, enable_gqa=True)

        if dtype in [torch.bfloat16, torch.float16]:
            math_ref = math_ref.to(dtype)

        self.assertEqual(actual, math_ref, atol=tol.atol, rtol=tol.rtol)

        if train:
            actual.sum().backward()
            math_ref.sum().backward()

            grad_q_actual, grad_k_actual, grad_v_actual = q.grad, k.grad, v.grad
            grad_q_ref, grad_k_ref, grad_v_ref = q2.grad, k2.grad, v2.grad

            self.assertFalse(grad_q_actual is None)
            self.assertFalse(grad_k_actual is None)
            self.assertFalse(grad_v_actual is None)
            self.assertEqual(grad_q_actual, grad_q_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)
            self.assertEqual(grad_k_actual, grad_k_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)
            self.assertEqual(grad_v_actual, grad_v_ref, atol=tol_grad.atol, rtol=tol_grad.rtol)

    @parametrize("n_heads", [[2, 4], [6, 4], [4, 0]])
    def test_flash_attention_for_cpu_invalid_num_heads(self, device, n_heads):
        # The CPU flash attention kernel maps query heads onto key/value heads
        # with num_head / kv_num_head, which used to SIGFPE (or index out of
        # bounds) when called directly with incompatible head counts.
        q_n_head, kv_n_head = n_heads
        batch_size, seq_len, head_dim = 2, 8, 16
        q = torch.randn(batch_size, q_n_head, seq_len, head_dim, device=device)
        k = torch.randn(batch_size, kv_n_head, seq_len, head_dim, device=device)
        v = torch.randn(batch_size, kv_n_head, seq_len, head_dim, device=device)
        msg = "must be a multiple of the number of key/value heads"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v)

        out = torch.randn_like(q)
        lse = torch.randn(batch_size, q_n_head, seq_len, device=device)
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                torch.randn_like(out), q, k, v, out, lse, 0.0, False)

        # key and value head counts must match
        v = torch.randn(batch_size, q_n_head, seq_len, head_dim, device=device)
        if kv_n_head != q_n_head:
            with self.assertRaisesRegex(RuntimeError, "Key and value must have the same number of heads"):
                torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v)

    def test_sdpa_with_inf(self, device):
        # https://github.com/pytorch/pytorch/issues/127055.
        full = torch.full((600, 600), float("-inf"), device=device)
        mask = torch.triu(full, diagonal=1) + torch.tril(full, diagonal=-10)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=torch.float32, requires_grad=False)
        input_shape = SdpaShape(1, 600, 2, 8)
        q = make_tensor(input_shape)
        k = make_tensor(input_shape)
        v = make_tensor(input_shape)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        self.assertEqual(math_ref, actual)

    def test_sdpa_backward_with_gradient(self, device):
        # https://github.com/pytorch/pytorch/issues/133671.
        def sdpa_helper():
            torch.manual_seed(777)
            query = (
                torch.empty(size=[2, 2, 49, 32], dtype=torch.float32, device=device)
                .uniform_(-1, 1)
                .requires_grad_(True)
            )
            key = (
                torch.empty(size=[2, 2, 49, 32], dtype=torch.float32, device=device)
                .uniform_(-1, 1)
                .requires_grad_(True)
            )
            value = (
                torch.empty(size=[2, 2, 49, 32], dtype=torch.float32, device=device)
                .uniform_(-1, 1)
                .requires_grad_(True)
            )
            res = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, None, 0.0, False
            )
            res_grad = (
                torch.empty_like(res, device=device)
                .uniform_(-1, 1)
            )
            res.backward(res_grad, retain_graph=True)
            return res, query.grad, key.grad, value.grad
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            res_ref, query_grad_ref, key_grad_ref, value_grad_ref = sdpa_helper()
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            res_actual, query_grad_actual, key_grad_actual, value_grad_actual = sdpa_helper()
        self.assertEqual(res_ref, res_actual)
        self.assertEqual(query_grad_ref, query_grad_actual)
        self.assertEqual(key_grad_ref, key_grad_actual)
        self.assertEqual(value_grad_ref, value_grad_actual)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("backend", [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])
    @parametrize("seq_len", [32, 64, 128])
    @parametrize("head_dim", [16, 32])
    @parametrize("dtype", [torch.float32, torch.float16])
    @decorateIf(
        unittest.skip('FlashAttention does not support masks on cuda'),
        lambda p: p['backend'] == SDPBackend.FLASH_ATTENTION and 'cuda' in str(p['device']),
    )
    @decorateIf(
        unittest.skip('EfficientAttention does not support masks on cpu'),
        lambda p: p['backend'] == SDPBackend.EFFICIENT_ATTENTION and 'cpu' in str(p['device']),
    )
    def test_fully_masked_out_rows(self, backend, device, seq_len, head_dim, dtype):
        def attention_inputs(seq_len, head_dim, device, dtype, mask_every_n_rows=4):
            query = torch.rand(1, 1, seq_len, head_dim, requires_grad=True, device=device, dtype=dtype)
            key = torch.rand(1, 1, seq_len, head_dim, requires_grad=True, device=device, dtype=dtype)
            value = torch.rand(1, 1, seq_len, head_dim, requires_grad=True, device=device, dtype=dtype)

            # Create a mask with deterministic row masking
            mask = torch.ones(1, 1, seq_len, seq_len, dtype=torch.bool, device=device)

            # Mask every nth row
            mask[0, 0, ::mask_every_n_rows, :] = False

            # Create a fixed pattern for element-wise masking
            element_mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
            element_mask[torch.arange(seq_len)[:, None] % 5 == torch.arange(seq_len) % 5] = True

            # Combine row masking and element-wise masking
            mask = mask & element_mask.unsqueeze(0).unsqueeze(0)

            return query, key, value, mask

        def compute_output_and_grads(query, key, value, mask, backend):
            with sdpa_kernel(backend):
                masked_out = scaled_dot_product_attention(query, key, value, attn_mask=mask)
                loss = masked_out.sum()
            grads = torch.autograd.grad(loss, [query, key, value])
            return masked_out, grads

        if backend == SDPBackend.FLASH_ATTENTION and "cuda" in str(device):
            self.skipTest("FlashAttention does not support masks on cuda")
        if backend == SDPBackend.EFFICIENT_ATTENTION and "cpu" in str(device):
            self.skipTest("EfficientAttention does not support masks on cpu")
        query, key, value, mask = attention_inputs(seq_len, head_dim, device, dtype)

        # Compute results for the tested backend
        backend_out, backend_grads = compute_output_and_grads(query, key, value, mask, backend)

        # Compute results for the Math backend
        math_out, math_grads = compute_output_and_grads(query, key, value, mask, SDPBackend.MATH)

        # Compare outputs
        torch.testing.assert_close(backend_out, math_out, atol=5e-3, rtol=0)
        self.assertFalse(backend_out.isnan().any())
        self.assertFalse(math_out.isnan().any())
        # Compare gradients
        for bg, mg in zip(backend_grads, math_grads):
            torch.testing.assert_close(bg, mg, atol=3e-3, rtol=0)
            self.assertFalse(bg.isnan().any())
            self.assertFalse(mg.isnan().any())

        # Check if masked rows are zero in output
        mask_sum = mask.sum(dim=-1, keepdim=True)
        masked_rows = (mask_sum == 0).expand_as(backend_out)
        self.assertTrue((mask_sum == 0).sum() > 0, "No fully masked out rows found")
        if not torch.all(backend_out[masked_rows] == 0):
            raise AssertionError(f"Non-zero values in fully masked rows for {backend=}")

        # Check if gradients for masked rows are zero
        grad_query = backend_grads[0]
        if not torch.all(grad_query[masked_rows] == 0):
            raise AssertionError(f"Non-zero gradients in fully masked rows for {backend=}")

    @parametrize("dtype", [torch.float32, torch.float16])
    @parametrize("fill_val", [float("inf")])
    def test_non_masked_rows_nan_props(self, device, dtype, fill_val):
        query = torch.randn(1, 2, 4, 16, device=device, dtype=dtype)
        # a single NaN in the query input
        query[0, 1, 2, 3] = fill_val
        query = query.detach().requires_grad_(True)
        key = torch.randn(1, 2, 4, 16, device=device, dtype=dtype, requires_grad=True)
        value = torch.randn(1, 2, 4, 16, device=device, dtype=dtype, requires_grad=True)

        out = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        self.assertTrue(torch.isnan(out).any())
        out.sum().backward()
        self.assertTrue(torch.isnan(query.grad).any())

    @parametrize("dtype", [torch.float32, torch.float16])
    def test_cpu_flash_attn_nan_propagation(self, dtype):
        # Setup tensors
        query = torch.full((1, 1, 16, 16), torch.nan, dtype=dtype)
        key = torch.randn(1, 1, 16, 16, dtype=dtype)
        value = torch.randn(1, 1, 16, 16, dtype=dtype)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False
            )

            # Check that output contains NaN
            self.assertTrue(torch.isnan(out).all())

    @parametrize("kernel", [SDPBackend.MATH])
    def test_scaled_dot_product_attention_math_with_negative_scale(self, device, kernel: SDPBackend):
        # https://github.com/pytorch/pytorch/issues/105190.
        def ref(x):
            v1 = torch.matmul(x, x.transpose(-1, -2))
            v2 = v1 / -0.0001
            v3 = v2.softmax(dim=-1)
            v4 = torch.matmul(v3, x)
            return v4

        x = torch.randn(1, 3, 64, 64, device=device)
        ref_result = ref(x)
        with sdpa_kernel(backends=[kernel]):
            sdp_math = torch.nn.functional.scaled_dot_product_attention(x, x, x, scale=-1.0 / 0.0001)
        self.assertEqual(ref_result, sdp_math)

class TestSDPAAccelerator(NNTestCase):
    """ Used to test GPU only functionality of scaled_dot_product_attention.
    Generalized from TestSDPACudaOnly; CUDA-specific tests remain guarded by
    PLATFORM_SUPPORTS_* gates that are False on non-CUDA accelerators.
    Quarks:
        There is some trickiness with this function. Its runtime behavior
        is dependent on the CUDA architecture you are testing it on. See
        `PLATFORM_SUPPORTS_FUSED_ATTENTION` at the top of the file.
        Summary:
            Math: always supported
            FlashAttention: Supported on sm80 or newer hardware
            MemEfficientAttention: Supported on sm50 or newer hardware
    """
    _do_cuda_memory_leak_check = True
    _do_cuda_non_default_stream = True
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention is not supported on this system")
    @unittest.skipIf(TEST_WITH_ROCM and not PLATFORM_SUPPORTS_CK_SDPA, "ROCm empty-batch handling is CK-only")
    def test_fused_attention_empty_batch(self, device):
        # Attention over zero rows is an empty result, not an error. The composite
        # scaled_dot_product_attention short-circuits an empty input before dispatching,
        # so only a caller that reaches the backend op directly -- as a compiled graph
        # does -- exercises this. ROCm used to abort here with "batch size must be
        # positive" while CUDA returned the empty result.
        dtype = torch.bfloat16
        num_heads, seqlen, head_dim = 4, 8, 64

        prev_fa_library = None
        if TEST_WITH_ROCM:
            # The internal build ships composable kernels, not AOTriton.
            prev_fa_library = torch.backends.cuda.preferred_rocm_fa_library()
            torch.backends.cuda.preferred_rocm_fa_library("ck")
        try:
            shape = (0, num_heads, seqlen, head_dim)
            q, k, v = (torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
                       for _ in range(3))

            out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[:2]
            self.assertEqual(out.shape, torch.Size(shape))
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(lse.shape, torch.Size((0, num_heads, seqlen)))

            # An empty forward must also produce empty grads rather than abort in mha_bwd.
            # Both grad shapes matter: a dense grad, and the stride-0 expanded grad that
            # out.sum().backward() produces -- the latter used to trip mha_bwd_ck's dout
            # contiguity check before it ever reached the empty-batch path.
            for label, reduce_fn in (
                ("dense grad", lambda t: t.backward(torch.randn_like(t))),
                ("scalar reduction", lambda t: t.sum().backward()),
            ):
                grad_q, grad_k, grad_v = (
                    torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
                    for _ in range(3)
                )
                grad_out = torch.ops.aten._scaled_dot_product_flash_attention(
                    grad_q, grad_k, grad_v)[0]
                reduce_fn(grad_out)
                for name, tensor in (("query", grad_q), ("key", grad_k), ("value", grad_v)):
                    self.assertIsNotNone(tensor.grad, f"{name} got no grad from {label}")
                    self.assertEqual(tensor.grad.shape, torch.Size(shape))

            # The remaining entries are ROCm-only. CUDA implements the empty-batch early
            # return in mha_fwd and mha_bwd but not in mha_varlen_fwd, whose
            # TORCH_CHECK(batch_size > 0) still aborts (flash_api.cpp), and its
            # mem-efficient path is separate code that makes no such guarantee.
            if not TEST_WITH_ROCM:
                return

            eff_out = torch.ops.aten._scaled_dot_product_efficient_attention(
                q.detach(), k.detach(), v.detach(), None, False)[0]
            self.assertEqual(eff_out.shape, torch.Size(shape))

            # Varlen entry: zero sequences, so cu_seqlens degenerates to a single 0.
            varlen_shape = (0, num_heads, head_dim)
            qv = torch.randn(varlen_shape, device=device, dtype=dtype)
            cu_seqlens = torch.zeros(1, device=device, dtype=torch.int32)
            varlen_out = torch.ops.aten._flash_attention_forward(
                qv, qv, qv, cu_seqlens, cu_seqlens, 0, 0, 0.0, False, False, scale=None)[0]
            self.assertEqual(varlen_out.shape, torch.Size(varlen_shape))
        finally:
            if prev_fa_library is not None:
                torch.backends.cuda.preferred_rocm_fa_library(prev_fa_library)

    @unittest.skipIf(not TEST_WITH_ROCM or not PLATFORM_SUPPORTS_CK_SDPA, "CK SDPA is ROCm-only")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Efficient Attention is not supported on this system")
    @setSdpaBackendsToDefaultFinally
    @parametrize("causal_variant", [CausalVariant.UPPER_LEFT, CausalVariant.LOWER_RIGHT])
    @parametrize("seq_lens", [(256, 1024), (1024, 256), (1, 128), (512, 512)])
    def test_mem_eff_attention_causal_variants_ck(self, device, causal_variant, seq_lens):
        # CK used to build a bottom-right mask for every causal variant, so the
        # top-left is_causal=True was wrong whenever seq_len_q != seq_len_k.
        seq_len_q, seq_len_k = seq_lens
        if causal_variant == CausalVariant.LOWER_RIGHT and seq_len_q > seq_len_k:
            self.skipTest("Lower right causal mask has fully masked rows when seq_len_q > seq_len_k")
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if torch.backends.cuda.preferred_rocm_fa_library() != torch._C._ROCmFABackend.Ck:
            self.skipTest("CK SDPA backend not available")
        dtype = torch.float16
        q = torch.randn(2, 4, seq_len_q, 64, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(2, 4, seq_len_k, 64, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(2, 4, seq_len_k, 64, device=device, dtype=dtype, requires_grad=True)
        grad_out = torch.randn(2, 4, seq_len_q, 64, device=device, dtype=dtype)

        def sdpa(q, k, v):
            if causal_variant == CausalVariant.UPPER_LEFT:
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(seq_len_q, seq_len_k))

        q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
        with sdpa_kernel(SDPBackend.MATH):
            out_ref = sdpa(q_ref, k_ref, v_ref)
        out_ref.backward(grad_out.float())

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = sdpa(q, k, v)
        out.backward(grad_out)

        self.assertEqual(out, out_ref.to(dtype), atol=2e-3, rtol=2e-3)
        for t, t_ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
            self.assertEqual(t.grad, t_ref.grad.to(dtype), atol=1e-2, rtol=1e-2)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    def test_cudnn_attention_sm107_runtime_version(self, device):
        unsupported = (
            torch.cuda.get_device_capability(device) == (10, 7)
            and torch.backends.cudnn.version() < 92500
        )
        query = torch.empty(2, 4, 128, 64, device=device, dtype=torch.float16)
        key = torch.empty_like(query)
        value = torch.empty_like(query)
        params = SDPAParams(query, key, value, None, 0.0, False, False)

        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH], set_priority=True):
            self.assertEqual(torch.backends.cuda.can_use_cudnn_attention(params), not unsupported)
            expected = SDPBackend.MATH if unsupported else SDPBackend.CUDNN_ATTENTION
            self.assertEqual(torch._fused_sdp_choice(query, key, value), expected.value)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @decorateIf(
        unittest.skip('Requires cuDNN 9.19-9.25.0 (except 9.24.1) on SM 10.x or 11.x'),
        lambda p: PLATFORM_SUPPORTS_CUDNN_ATTENTION and (not (torch.cuda.get_device_capability()[0] in (10, 11) and 91900 <= (torch.backends.cudnn.version() or 0) <= 92500 and (not 92400 < (torch.backends.cudnn.version() or 0) < 92500))),
    )
    def test_cudnn_attention_decode_disabled_on_affected_blackwell(self, device):
        # See #193893 and #194927 for reasoning
        # TODO: Remove this test when fixed and disable is no longer needed
        cudnn_version = torch.backends.cudnn.version() or 0
        device_capability = torch.cuda.get_device_capability()
        affected_arch = device_capability[0] in (10, 11)
        # cuDNN versions 9.19-9.25.0 (except 9.24.1) on SM 10.x and 11.x are disabled
        # This check also allows possible future 9.24 patch versions without a rewrite
        if not (affected_arch and (91900 <= cudnn_version <= 92500) and not (92400 < cudnn_version < 92500)):
            self.skipTest("Requires cuDNN 9.19-9.25.0 (except 9.24.1) on SM 10.x or 11.x")

        query = torch.randn(2, 8, 1, 64, device=device, dtype=torch.float16)
        key = torch.randn(2, 8, 128, 64, device=device, dtype=torch.float16)
        value = torch.randn(2, 8, 128, 64, device=device, dtype=torch.float16)
        params = SDPAParams(query, key, value, None, 0.0, False, False)

        self.assertFalse(torch.backends.cuda.can_use_cudnn_attention(params))
        with self.assertRaisesRegex(RuntimeError, "cuDNN SDPA decode is disabled"):
            torch.ops.aten._scaled_dot_product_cudnn_attention.default(
                query, key, value, None, False, 0.0, False, False
            )
        with self.assertRaisesRegex(RuntimeError, "cuDNN SDPA decode is disabled"):
            torch.ops.aten._cudnn_attention_forward.default(
                query, key, value, None, None, None, 1, 128, False, 0.0, False, False
            )

    # TODO USED FOR TESTING THE SCORES, e.g. testing ALIBI we don't need this now
    def normalize_flash_attn_S(
        self,
        attn_unnorm,
        q,
        k,
        v,
        query_padding_mask=None,
        key_padding_mask=None,
        attn_bias=None,
        is_dropout=False,
        causal=False,
        window_size=(-1, -1),  # -1 means infinite window size
        scale=None,
    ):
        """
        Arguments:
            q: (batch_size, seqlen_q, nheads, head_dim)
            k, v: (batch_size, seqlen_k, nheads, head_dim)
            key_padding_mask: (batch_size, seqlen_q)
            attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        Output:
            softmax_lse: (batch_size, nheads, seqlen_q)
            softmax_max: (batch_size, nheads, seqlen_q)
        """
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if causal:
            window_size = (window_size[0], 0)
        q, k, v = q.float(), k.float(), v.float()
        _, seqlen_q, _, head_dim = q.shape
        seqlen_k = k.shape[1]
        b = q.shape[0]
        from torch.nn.attention.bias import _calculate_scale
        scale = _calculate_scale(head_dim, scale)
        scores = torch.matmul(q.transpose(1, 2) * scale, k.permute(0, 2, 3, 1))
        if key_padding_mask is not None:
            scores.masked_fill_(~key_padding_mask.view(b, 1, 1, -1), float("-inf"))
        if window_size[0] >= 0 or window_size[1] >= 0:
            local_mask = self.construct_local_mask(
                seqlen_q,
                seqlen_k,
                window_size,
                query_padding_mask,
                key_padding_mask,
                q.device,
            )
            scores.masked_fill_(local_mask, float("-inf"))
        if attn_bias is not None:
            scores = scores + attn_bias.to(dtype=scores.dtype)
        block_size_n = _get_block_size_n(scores.device, head_dim, is_dropout, causal)
        scores_block = scores.split(block_size_n, dim=-1)
        lse_block = torch.stack([torch.logsumexp(s, dim=-1) for s in scores_block], dim=-1)
        lse = torch.logsumexp(lse_block, dim=-1)
        # lse could be -inf (i.e. all values in scores are -inf), and we want to set those to inf
        # so that when we do torch.exp(m - lse), we get 0.0 instead of NaN.
        lse[lse == float("-inf")] = float("inf")
        scores_max_block = torch.stack([torch.amax(s, dim=-1) for s in scores_block], dim=-1)
        cummax_block = torch.cummax(scores_max_block.flip(-1), dim=-1).values.flip(-1).unbind(dim=-1)
        attn_unnorm_block = attn_unnorm.split(block_size_n, dim=-1)
        attn_norm = torch.cat(
            [
                a * (torch.exp(m - lse)).unsqueeze(-1)
                for a, m in zip(attn_unnorm_block, cummax_block)
            ],
            dim=-1,
        )
        if query_padding_mask is not None:
            attn_norm.masked_fill_(~query_padding_mask.view(b, 1, -1, 1), 0.0)
            # attn_norm.masked_fill_(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
        return attn_norm.to(dtype=attn_unnorm.dtype)

    def construct_local_mask(self, seqlen_q, seqlen_k, window_size, query_padding_mask, key_padding_mask, device):
        # row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
        row_idx = torch.arange(seqlen_q, device=device, dtype=torch.long).view(-1, 1)
        col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
        sk = (
            seqlen_k
            if key_padding_mask is None
            else key_padding_mask.sum(-1).view(-1, 1, 1, 1)
            # else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
        )
        sq = (
            seqlen_q
            if query_padding_mask is None
            else query_padding_mask.sum(-1).view(-1, 1, 1, 1)
            # else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
        )
        if window_size[0] < 0:
            return col_idx > row_idx + sk - sq + window_size[1]
        else:
            sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
            return torch.logical_or(
                col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
                col_idx < row_idx + sk - sq - window_size[0],
            )

    def convert_flash_attn_S_to_softmax(
        self,
        S,
        seqlen_q,
        seqlen_k,
        query_padding_mask,
        key_padding_mask,
        causal=False,
        window_size=(-1, -1),  # -1 means infinite window size
    ):
        """FlashAttention stores the S matrix in a different way.
        Arguments:
            S: (batch_size, nheads, seqlen_q, seqlen_k)
            query_padding_mask: (batch_size, seqlen_q)
            key_padding_mask: (batch_size, seqlen_k)
        """
        if TEST_WITH_ROCM:
            return S
        if (query_padding_mask is None and key_padding_mask is None
                and seqlen_q <= S.size(-2) and seqlen_k <= S.size(-1)):
            converted = S[:, :, :seqlen_q, :seqlen_k]
            if causal:
                window_size = (window_size[0], 0)
            if window_size[0] >= 0 or window_size[1] >= 0:
                local_mask = self.construct_local_mask(seqlen_q, seqlen_k, window_size, None, None, S.device)
                converted = converted.masked_fill(local_mask, 0.0)
            return converted
        b = S.shape[0]

        if causal:
            window_size = (window_size[0], 0)
        seqlen_q_rounded, seqlen_k_rounded = S.shape[-2:]
        S_converted = S
        if window_size[0] >= 0 or window_size[1] >= 0:
            local_mask = self.construct_local_mask(
                seqlen_q,
                seqlen_k,
                window_size,
                query_padding_mask,
                key_padding_mask,
                S.device,
            )
            local_mask = F.pad(
                local_mask,
                (0, seqlen_k_rounded - seqlen_k, 0, seqlen_q_rounded - seqlen_q),
                value=True,
            )
            S_converted = S_converted.masked_fill(local_mask, 0.0)

        # Need to zero out things not in attention_mask in case S was initialized with random values
        # and some of those values aren't overwritten.
        seqlen_q_og = (
            query_padding_mask.shape[-1] if query_padding_mask is not None else seqlen_q_rounded
        )
        if query_padding_mask is not None:
            query_padding_mask = F.pad(query_padding_mask, (0, seqlen_q_rounded - seqlen_q_og))
            # S_converted = S_converted.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
            S_converted = S_converted.masked_fill(~query_padding_mask.view(b, 1, -1, 1), 0.0)
        seqlen_k_og = key_padding_mask.shape[-1] if key_padding_mask is not None else seqlen_k
        if key_padding_mask is not None:
            key_padding_mask = F.pad(key_padding_mask, (0, seqlen_k_rounded - seqlen_k_og))
            S_converted = S_converted.masked_fill(~key_padding_mask.view(b, 1, 1, -1), 0.0)
            # S_converted = S_converted.masked_fill(rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0)
        S_converted = F.pad(S_converted, (0, 0, 0, seqlen_q_og - seqlen_q_rounded))
        S_converted = F.pad(S_converted, (0, seqlen_k_og - seqlen_k_rounded))
        return S_converted[:, :, :seqlen_q, :seqlen_k]

    @onlyCUDA
    @parametrize("lengths", [(4, 4), (143, 127), (143, 579), (256, 256), (2048, 2048)])
    @parametrize("causal", [False, True])
    @parametrize("window_size", [(-1, -1), (2, 1)])
    @parametrize("dtype", [torch.float16, torch.float32])
    def test_flash_dropout_mask_dense_matches_padding(self, device, lengths, causal, window_size, dtype):
        seq_len_q, seq_len_k = lengths
        rounded_q = ((seq_len_q + 127) // 128) * 128
        rounded_k = ((seq_len_k + 127) // 128) * 128
        scores = torch.randn((2, 2, rounded_q, rounded_k), device=device, dtype=dtype, requires_grad=True)
        original = scores.detach().clone()
        query_mask = torch.ones((2, seq_len_q), device=device, dtype=torch.bool)
        key_mask = torch.ones((2, seq_len_k), device=device, dtype=torch.bool)
        expected = self.convert_flash_attn_S_to_softmax(
            scores, seq_len_q, seq_len_k, query_mask, key_mask, causal=causal, window_size=window_size)
        actual = self.convert_flash_attn_S_to_softmax(
            scores, seq_len_q, seq_len_k, None, None, causal=causal, window_size=window_size)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual >= 0, expected >= 0)
        grad = torch.randn_like(actual)
        self.assertEqual(torch.autograd.grad(actual, scores, grad)[0],
                         torch.autograd.grad(expected, scores, grad)[0], atol=0, rtol=0)
        self.assertEqual(scores, original, atol=0, rtol=0)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    def test_cudnn_attention_different_dk_dv(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim_k, head_dim_v = 32, 16, 128, 64
        seq_len = 640
        q_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        k_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        v_shape = SdpaShape(batch, num_heads, seq_len, head_dim_v)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous().to(torch.float32),
                key.contiguous().to(torch.float32),
                value.contiguous().to(torch.float32),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @decorateIf(
        unittest.skip("cuDNN deterministic attention backward is not supported on this arch/cuDNN version"),
        lambda p: not _cudnn_supports_deterministic_attention_backward(p["device"], p["layout"]),
    )
    @parametrize("layout", ["dense", "nested"])
    def test_cudnn_attention_backward_determinism(self, device, layout):
        # scaled_dot_product_attention never selects cuDNN in deterministic mode, so call the ops directly
        num_heads, head_dim = 16, 128
        make = partial(torch.randn, device=device, dtype=torch.bfloat16)
        if layout == "dense":
            shapes = [(2, num_heads, 4096, head_dim)]
        else:
            shapes = [(num_heads, n, head_dim) for n in (1024, 3072, 2048, 2048)]

        def make_input():
            if layout == "dense":
                return make(*shapes[0])
            return torch.nested.nested_tensor([make(*s) for s in shapes])

        def flatten(t):
            return torch.cat([x.reshape(-1) for x in t.unbind()]) if t.is_nested else t

        query, key, value, grad_out = (make_input() for _ in range(4))

        def grads():
            out, lse, cum_q, cum_k, max_q, max_k, seed, offset, _ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                query, key, value, None, True, 0.0, False, False)
            return [flatten(g) for g in torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                grad_out, query, key, value, out, lse, seed, offset, None, cum_q, cum_k, max_q, max_k, 0.0, False)]

        # Build the backward graph in non-deterministic mode first so that the deterministic runs
        # below also check that the graph cache key tells the two modes apart.
        grads()
        with DeterministicGuard(True):
            expected = grads()
            for _ in range(10):
                self.assertEqual(grads(), expected, atol=0, rtol=0)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @decorateIf(
        unittest.skip("deterministic cuDNN attention backward is supported on this arch/cuDNN version"),
        lambda p: _cudnn_supports_deterministic_attention_backward(p["device"], p["layout"]),
    )
    @parametrize("layout", ["dense", "nested"])
    def test_cudnn_attention_backward_deterministic_unsupported(self, device, layout):
        # Configs without a deterministic cuDNN backward must fail up front in strict
        # mode instead of silently running nondeterministically.
        num_heads, head_dim = 16, 128
        make = partial(torch.randn, device=device, dtype=torch.bfloat16)

        def make_input():
            if layout == "dense":
                return make(2, num_heads, 4096, head_dim)
            return torch.nested.nested_tensor(
                [make(num_heads, n, head_dim) for n in (1024, 3072, 2048, 2048)])

        query, key, value, grad_out = (make_input() for _ in range(4))

        with DeterministicGuard(True):
            out, lse, cum_q, cum_k, max_q, max_k, seed, offset, _ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                query, key, value, None, True, 0.0, False, False)
            with self.assertRaisesRegex(RuntimeError, "does not have a deterministic implementation"):
                torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                    grad_out, query, key, value, out, lse, seed, offset, None, cum_q, cum_k, max_q, max_k, 0.0, False)

    @tf32_off()
    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    @setSdpaBackendsToDefaultFinally
    @parametrize("enable_gqa", [False, True])
    def test_mqa_singleton_head_broadcast(self, device, enable_gqa):
        """Singleton KV heads should use fused attention with either GQA mode."""
        if TEST_WITH_ROCM:
            # TODO: Enable GQA/MQA for CK backend
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        make_tensor = partial(
            torch.randn, device=device, dtype=torch.float32, requires_grad=True
        )
        query = make_tensor(2, 8, 16, 32)
        key = make_tensor(2, 1, 32, 32)
        value = make_tensor(2, 1, 32, 32)
        grad_out = torch.randn(2, 8, 16, 32, device=device)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = scaled_dot_product_attention(
                query, key, value, enable_gqa=enable_gqa
            )
            expected_grads = torch.autograd.grad(
                expected, (query, key, value), grad_out
            )

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = scaled_dot_product_attention(
                query, key, value, enable_gqa=enable_gqa
            )
            actual_grads = torch.autograd.grad(
                actual, (query, key, value), grad_out
            )

        self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=1e-4, rtol=1e-4)

    @tf32_off()
    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.float32, torch.float16])
    @parametrize(
        "num_query_heads,num_kv_heads,is_causal,use_attn_mask,q_layout,k_layout,v_layout",
        [
            (8, 2, False, True, "padded", "sequence_sliced", "transposed"),
            (8, 4, True, False, "transposed", "offset", "head_sliced"),
            (6, 2, False, False, "sequence_sliced", "batch_expanded", "padded"),
        ],
    )
    def test_mem_efficient_attention_gqa(
        self,
        device,
        dtype,
        num_query_heads,
        num_kv_heads,
        is_causal,
        use_attn_mask,
        q_layout,
        k_layout,
        v_layout,
    ):
        """Map query heads to KV groups while keeping masks query-head indexed."""
        if TEST_WITH_ROCM:
            # TODO: Enable GQA/MQA for CK backend
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        query = make_strided_sdpa_input(
            (2, num_query_heads, 16, 32), q_layout, device, dtype
        )
        key = make_strided_sdpa_input(
            (2, num_kv_heads, 32, 32), k_layout, device, dtype
        )
        value = make_strided_sdpa_input(
            (2, num_kv_heads, 32, 16), v_layout, device, dtype
        )
        attn_mask = (
            make_strided_sdpa_input(
                (2, num_query_heads, 16, 32), "offset", device, dtype
            )
            if use_attn_mask
            else None
        )
        grad_out = torch.randn(
            2, num_query_heads, 16, 16, device=device, dtype=dtype
        )
        inputs = (query, key, value, attn_mask) if attn_mask is not None else (query, key, value)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=True,
            )
            expected_grads = torch.autograd.grad(expected, inputs, grad_out)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=True,
            )
            actual_grads = torch.autograd.grad(actual, inputs, grad_out)

        forward_tolerance = 1e-2 if dtype == torch.float16 else 1e-5
        grad_tolerance = 1e-1 if dtype == torch.float16 else 1e-4
        self.assertEqual(
            actual,
            expected,
            atol=forward_tolerance,
            rtol=forward_tolerance,
        )
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(
                actual_grad,
                expected_grad,
                atol=grad_tolerance,
                rtol=grad_tolerance,
            )

    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    @setSdpaBackendsToDefaultFinally
    def test_mem_efficient_attention_gqa_dropout(self, device):
        """GQA should preserve query-head dropout and mask semantics."""
        if TEST_WITH_ROCM:
            # TODO: Enable GQA/MQA for CK backend
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        batch, num_query_heads, num_kv_heads = 2, 6, 2
        group_size = num_query_heads // num_kv_heads
        query = make_strided_sdpa_input(
            (batch, num_query_heads, 17, 32), "sequence_sliced", device, torch.float32
        )
        key = make_strided_sdpa_input(
            (batch, num_kv_heads, 33, 32), "offset", device, torch.float32
        )
        value = make_strided_sdpa_input(
            (batch, num_kv_heads, 33, 24), "transposed", device, torch.float32
        )
        attn_mask = make_strided_sdpa_input(
            (batch, num_query_heads, 17, 33), "padded", device, torch.float32
        )
        grad_out = torch.randn(
            batch, num_query_heads, 17, 24, device=device, dtype=torch.float32
        )

        query_expanded = query.detach().clone().requires_grad_()
        key_expanded = (
            key.detach().repeat_interleave(group_size, dim=1).requires_grad_()
        )
        value_expanded = (
            value.detach().repeat_interleave(group_size, dim=1).requires_grad_()
        )
        attn_mask_expanded = attn_mask.detach().clone().requires_grad_()

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            torch.cuda.manual_seed(1234)
            actual = scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask,
                dropout_p=0.2,
                scale=0.37,
                enable_gqa=True,
            )
            torch.cuda.manual_seed(1234)
            expected = scaled_dot_product_attention(
                query_expanded,
                key_expanded,
                value_expanded,
                attn_mask_expanded,
                dropout_p=0.2,
                scale=0.37,
            )

        actual_grads = torch.autograd.grad(
            actual, (query, key, value, attn_mask), grad_out
        )
        expanded_grads = torch.autograd.grad(
            expected,
            (query_expanded, key_expanded, value_expanded, attn_mask_expanded),
            grad_out,
        )
        expected_grads = (
            expanded_grads[0],
            expanded_grads[1]
            .unflatten(1, (num_kv_heads, group_size))
            .sum(2),
            expanded_grads[2]
            .unflatten(1, (num_kv_heads, group_size))
            .sum(2),
            expanded_grads[3],
        )

        self.assertEqual(actual, expected, atol=2e-5, rtol=2e-5)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=4e-4, rtol=3e-4)

    @tf32_off()
    @skipIfRocm
    @skipIfXpu(msg="aten::_efficient_attention_forward not supported on XPU")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    @parametrize("num_query_heads,num_kv_heads,q_len,kv_len,head_dim,value_dim", [
        (6, 2, 17, 4096, 64, 40),
        (65536, 1, 2, 129, 8, 8),
    ])
    def test_mem_efficient_attention_gqa_split_key(
        self, device, num_query_heads, num_kv_heads, q_len, kv_len, head_dim, value_dim
    ):
        """Split-key backward should reduce per-query-head KV gradients."""
        batch = 1
        query = torch.randn(
            batch, num_query_heads, q_len, head_dim, device=device, requires_grad=True
        )
        key = torch.randn(
            batch, num_kv_heads, kv_len, head_dim, device=device, requires_grad=True
        )
        value = torch.randn(
            batch, num_kv_heads, kv_len, value_dim, device=device, requires_grad=True
        )
        grad_out = torch.randn(batch, num_query_heads, q_len, value_dim, device=device)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = scaled_dot_product_attention(
                query, key, value, enable_gqa=True
            )
        expected_grads = torch.autograd.grad(expected, (query, key, value), grad_out)

        query_bmhd = query.detach().transpose(1, 2)
        key_bmhd = key.detach().transpose(1, 2)
        value_bmhd = value.detach().transpose(1, 2)
        output, logsumexp, seed, offset, max_q, max_k = (
            torch.ops.aten._efficient_attention_forward.default(
                query_bmhd,
                key_bmhd,
                value_bmhd,
                None,
                None,
                None,
                None,
                None,
                0.0,
                0,
                True,
            )
        )
        grad_query, grad_key, grad_value, _ = (
            torch.ops.aten._efficient_attention_backward.default(
                grad_out.transpose(1, 2),
                query_bmhd,
                key_bmhd,
                value_bmhd,
                None,
                output,
                None,
                None,
                max_q,
                max_k,
                logsumexp,
                0.0,
                seed,
                offset,
                0,
                False,
                num_splits_key=4,
            )
        )
        actual_grads = (
            grad_query.transpose(1, 2),
            grad_key.transpose(1, 2),
            grad_value.transpose(1, 2),
        )

        self.assertEqual(output.transpose(1, 2), expected, atol=3e-5, rtol=2e-5)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=5e-4, rtol=4e-4)

    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Memory efficient attention is not supported on this system",
    )
    @parametrize("q_len,k_len,head_dim", [(80, 48, 64), (192, 64, 160)])
    @decorateIf(
        unittest.skip('large head dimensions require SM80 or later'),
        lambda p: p['head_dim'] > 64 and (not MEM_EFF_CAPABILITY_MATCHES_SM80),
    )
    def test_mem_efficient_bottom_right_fully_masked_rows(
        self, device, q_len, k_len, head_dim
    ):
        if head_dim > 64 and not MEM_EFF_CAPABILITY_MATCHES_SM80:
            self.skipTest("large head dimensions require SM80 or later")
        torch.manual_seed(42)
        query = torch.randn(
            1,
            2,
            q_len,
            head_dim,
            device=device,
            dtype=torch.float16,
            requires_grad=True,
        )
        key = torch.randn(
            1,
            2,
            k_len,
            head_dim,
            device=device,
            dtype=torch.float16,
            requires_grad=True,
        )
        value = torch.randn_like(key, requires_grad=True)
        grad_out = torch.randn_like(query)
        mask = torch.ones(q_len, k_len, dtype=torch.bool, device=device).tril(
            diagonal=k_len - q_len
        )

        with sdpa_kernel(SDPBackend.MATH):
            expected = scaled_dot_product_attention(
                query, key, value, attn_mask=mask
            )
        expected_grads = torch.autograd.grad(
            expected, (query, key, value), grad_out, retain_graph=True
        )

        with (
            sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),
            use_deterministic_algorithims(True, warn_only=False),
        ):
            actual = scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=causal_lower_right(q_len, k_len),
            )
            actual_grads = torch.autograd.grad(
                actual, (query, key, value), grad_out
            )

        self.assertEqual(actual, expected, atol=3e-3, rtol=2e-3)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=3e-3, rtol=2e-3)

        fully_masked = q_len - k_len
        self.assertEqual(
            actual[:, :, :fully_masked],
            torch.zeros_like(actual[:, :, :fully_masked]),
        )
        self.assertEqual(
            actual_grads[0][:, :, :fully_masked],
            torch.zeros_like(actual_grads[0][:, :, :fully_masked]),
        )

    @tf32_off()
    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_forward'")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Memory efficient attention is not supported on this system",
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize(
        "causal_variant", [CausalVariant.UPPER_LEFT, CausalVariant.LOWER_RIGHT]
    )
    @parametrize("head_dim", [32, 160])
    @decorateIf(
        unittest.skip('large head dimensions require SM80 or later'),
        lambda p: p['head_dim'] > 64 and (not MEM_EFF_CAPABILITY_MATCHES_SM80),
    )
    def test_mem_efficient_causal_window(self, device, causal_variant, head_dim):
        if TEST_WITH_ROCM:
            # CK mem-efficient attention does not support window_size; pin AOTriton.
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        if head_dim > 64 and not MEM_EFF_CAPABILITY_MATCHES_SM80:
            self.skipTest("large head dimensions require SM80 or later")
        torch.manual_seed(42)
        q_len, k_len, window_size = 96, 64, 17
        make_tensor = partial(
            torch.randn, device=device, dtype=torch.float32, requires_grad=True
        )
        query = make_tensor(1, 2, q_len, head_dim)
        key = make_tensor(1, 2, k_len, head_dim)
        value = make_tensor(1, 2, k_len, 24)
        grad_out = torch.randn(1, 2, q_len, 24, device=device)
        q_index = torch.arange(q_len, device=device)[:, None]
        k_index = torch.arange(k_len, device=device)[None, :]
        diagonal = k_len - q_len if causal_variant == CausalVariant.LOWER_RIGHT else 0
        mask = (k_index <= q_index + diagonal) & (
            k_index > q_index + diagonal - window_size
        )

        with sdpa_kernel(SDPBackend.MATH):
            expected = scaled_dot_product_attention(
                query, key, value, attn_mask=mask
            )
        expected_grads = torch.autograd.grad(
            expected, (query, key, value), grad_out, retain_graph=True
        )

        with use_deterministic_algorithims(True, warn_only=False):
            actual = torch.ops.aten._efficient_attention_forward.default(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                None,
                None,
                None,
                None,
                None,
                0.0,
                int(causal_variant),
                True,
                window_size=window_size,
            )[0].transpose(1, 2)
            actual_grads = torch.autograd.grad(
                actual, (query, key, value), grad_out
            )

        self.assertEqual(actual, expected, atol=5e-4, rtol=5e-4)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=5e-4, rtol=5e-4)

    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_forward'")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Memory efficient attention is not supported on this system",
    )
    @parametrize("shared_storage_dqdkdv", [False, True])
    def test_mem_efficient_bottom_right_varlen_fully_masked_rows(
        self, device, shared_storage_dqdkdv
    ):
        torch.manual_seed(42)
        # Equal totals enable shared gradient storage; the first sequence skips
        # a full query block and the second exercises a partial block.
        q_lengths = (192, 80, 64)
        k_lengths = (64, 48, 224)
        query = torch.randn(
            1,
            sum(q_lengths),
            2,
            64,
            device=device,
            dtype=torch.float16,
            requires_grad=True,
        )
        key = torch.randn(
            1,
            sum(k_lengths),
            2,
            64,
            device=device,
            dtype=torch.float16,
            requires_grad=True,
        )
        value = torch.randn_like(key, requires_grad=True)
        cu_seqlens_q = torch.tensor(
            [0, *itertools.accumulate(q_lengths)], device=device, dtype=torch.int32
        )
        cu_seqlens_k = torch.tensor(
            [0, *itertools.accumulate(k_lengths)], device=device, dtype=torch.int32
        )

        expected_sequences = []
        q_start = k_start = 0
        for q_len, k_len in zip(q_lengths, k_lengths):
            q_end, k_end = q_start + q_len, k_start + k_len
            mask = torch.ones(q_len, k_len, dtype=torch.bool, device=device).tril(
                diagonal=k_len - q_len
            )
            with sdpa_kernel(SDPBackend.MATH):
                expected_sequences.append(
                    scaled_dot_product_attention(
                        query[:, q_start:q_end].transpose(1, 2),
                        key[:, k_start:k_end].transpose(1, 2),
                        value[:, k_start:k_end].transpose(1, 2),
                        attn_mask=mask,
                    ).transpose(1, 2)
                )
            q_start, k_start = q_end, k_end
        expected = torch.cat(expected_sequences, dim=1)
        grad_out = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(
            expected, (query, key, value), grad_out, retain_graph=True
        )

        # Deterministic mode fills empty allocations with NaNs, exposing rows
        # skipped by the forward or backward kernel.
        with use_deterministic_algorithims(True, warn_only=False):
            actual, logsumexp, seed, offset, max_q, max_k = (
                torch.ops.aten._efficient_attention_forward.default(
                    query,
                    key,
                    value,
                    None,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max(q_lengths),
                    max(k_lengths),
                    0.0,
                    int(CausalVariant.LOWER_RIGHT),
                    True,
                )
            )
            if shared_storage_dqdkdv:
                actual_grads = torch.ops.aten._efficient_attention_backward.default(
                    grad_out,
                    query,
                    key,
                    value,
                    None,
                    actual,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_q,
                    max_k,
                    logsumexp,
                    0.0,
                    seed,
                    offset,
                    int(CausalVariant.LOWER_RIGHT),
                    False,
                    shared_storage_dqdkdv=True,
                )[:3]
            else:
                actual_grads = torch.autograd.grad(
                    actual, (query, key, value), grad_out
                )

        self.assertEqual(actual, expected, atol=3e-3, rtol=2e-3)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=3e-3, rtol=2e-3)

        fully_masked = q_lengths[0] - k_lengths[0]
        self.assertEqual(
            actual[:, :fully_masked],
            torch.zeros_like(actual[:, :fully_masked]),
        )
        self.assertEqual(
            actual_grads[0][:, :fully_masked],
            torch.zeros_like(actual_grads[0][:, :fully_masked]),
        )

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support Efficient Attention")
    @tf32_off()
    def test_mem_efficient_varlen_large_batch(self, device):
        batch, seq_len, heads, head_dim = 65536, 2, 1, 8
        inputs = tuple(torch.randn(
            batch, heads, seq_len, head_dim, device=device, requires_grad=True
        ) for _ in range(3))
        grad_out = torch.randn_like(inputs[0])
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(*inputs)
        expected_grads = torch.autograd.grad(expected, inputs, grad_out)
        packed = tuple(t.transpose(1, 2).reshape(1, batch * seq_len, heads, head_dim) for t in inputs)
        cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, device=device, dtype=torch.int32)
        actual = torch.ops.aten._efficient_attention_forward(
            *packed, None, cu_seqlens, cu_seqlens, seq_len, seq_len, 0.0, 0, True)[0]
        actual = actual.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
        actual_grads = torch.autograd.grad(actual, inputs, grad_out)
        self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_backward'")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Memory efficient attention is not supported on this system",
    )
    def test_mem_efficient_shared_storage_requires_matching_value_dim(self, device):
        q_lengths = (192, 64)
        k_lengths = (64, 192)
        query = torch.randn(1, sum(q_lengths), 2, 64, device=device)
        key = torch.randn_like(query)
        value = torch.randn(1, sum(k_lengths), 2, 40, device=device)
        cu_seqlens_q = torch.tensor(
            [0, *itertools.accumulate(q_lengths)], device=device, dtype=torch.int32
        )
        cu_seqlens_k = torch.tensor(
            [0, *itertools.accumulate(k_lengths)], device=device, dtype=torch.int32
        )
        output = torch.empty(1, sum(q_lengths), 2, 40, device=device)
        logsumexp = torch.empty(len(q_lengths), 2, max(q_lengths), device=device)
        seed = torch.empty((), dtype=torch.int64, device=device)
        offset = torch.empty((), dtype=torch.int64, device=device)

        with self.assertRaisesRegex(RuntimeError, "same embed dim"):
            torch.ops.aten._efficient_attention_backward.default(
                torch.empty_like(output),
                query,
                key,
                value,
                None,
                output,
                cu_seqlens_q,
                cu_seqlens_k,
                max(q_lengths),
                max(k_lengths),
                logsumexp,
                0.0,
                seed,
                offset,
                int(CausalVariant.LOWER_RIGHT),
                False,
                shared_storage_dqdkdv=True,
            )

    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_backward'")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    def test_mem_efficient_backward_meta_strides_match_device(self, device):
        # [B, M, H, K] views of [B, H, M, K] tensors, so the inputs are not contiguous.
        def make(heads):
            return torch.randn(
                2, heads, 16, 32, device=device, dtype=torch.float16
            ).transpose(1, 2)

        attention_forward = torch.ops.aten._efficient_attention_forward.default
        attention_backward = torch.ops.aten._efficient_attention_backward.default
        for kv_heads, shared_storage in ((4, False), (4, True), (2, False)):
            with self.subTest(kv_heads=kv_heads, shared_storage=shared_storage):
                query, key, value = make(4), make(kv_heads), make(kv_heads)
                output, logsumexp, seed, offset, max_q, max_k = attention_forward(
                    query, key, value, None, None, None, None, None, 0.0, 0, True
                )
                args = (torch.randn_like(output), query, key, value, None, output, None, None)
                args += (max_q, max_k, logsumexp, 0.0, seed, offset, 0, False)
                grads = attention_backward(*args, shared_storage_dqdkdv=shared_storage)
                meta_args = [a.to("meta") if isinstance(a, torch.Tensor) else a for a in args]
                meta_grads = attention_backward(*meta_args, shared_storage_dqdkdv=shared_storage)
                for grad, meta_grad in zip(grads[:3], meta_grads[:3]):
                    self.assertEqual(meta_grad.shape, grad.shape)
                    self.assertEqual(meta_grad.stride(), grad.stride())

    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_forward'")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Memory efficient attention is not supported on this system")
    def test_mem_efficient_attention_zero_heads(self, device):
        """Zero-head low-level attention should return empty outputs and gradients."""
        query = torch.empty(2, 3, 0, 8, device=device)
        key = torch.empty(2, 4, 0, 8, device=device)
        value = torch.empty(2, 4, 0, 16, device=device)
        output, logsumexp, seed, offset, max_q, max_k = (
            torch.ops.aten._efficient_attention_forward.default(
                query,
                key,
                value,
                None,
                None,
                None,
                None,
                None,
                0.0,
                0,
                True,
            )
        )
        grad_query, grad_key, grad_value, _ = (
            torch.ops.aten._efficient_attention_backward.default(
                torch.empty_like(output),
                query,
                key,
                value,
                None,
                output,
                None,
                None,
                max_q,
                max_k,
                logsumexp,
                0.0,
                seed,
                offset,
                0,
                False,
            )
        )

        self.assertEqual(output.shape, (2, 3, 0, 16))
        self.assertEqual(logsumexp.shape[:2], (2, 0))
        for grad, source in zip(
            (grad_query, grad_key, grad_value), (query, key, value)
        ):
            self.assertEqual(grad.shape, source.shape)
            self.assertEqual(grad.numel(), 0)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @parametrize(
        "fused_kernel",
        [SDPBackend.FLASH_ATTENTION, ] if TEST_XPU else [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION],
    )
    @decorateIf(
        unittest.skip('Flash attention is not supported on this system'),
        lambda p: p['fused_kernel'] == SDPBackend.FLASH_ATTENTION and (not PLATFORM_SUPPORTS_FLASH_ATTENTION),
    )
    @decorateIf(
        unittest.skip('cuDNN attention is not supported on this system'),
        lambda p: p['fused_kernel'] == SDPBackend.CUDNN_ATTENTION and (not PLATFORM_SUPPORTS_CUDNN_ATTENTION),
    )
    def test_mqa_singleton_head_broadcast_native_cuda(self, device, fused_kernel: SDPBackend):
        """Native GQA backends should accept implicit MQA broadcasting."""
        if fused_kernel == SDPBackend.FLASH_ATTENTION and not PLATFORM_SUPPORTS_FLASH_ATTENTION:
            self.skipTest("Flash attention is not supported on this system")
        if fused_kernel == SDPBackend.CUDNN_ATTENTION and not PLATFORM_SUPPORTS_CUDNN_ATTENTION:
            self.skipTest("cuDNN attention is not supported on this system")

        query = torch.randn(2, 8, 16, 32, device=device, dtype=torch.float16)
        key = torch.randn(2, 1, 32, 32, device=device, dtype=torch.float16)
        value = torch.randn(2, 1, 32, 32, device=device, dtype=torch.float16)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = scaled_dot_product_attention(query, key, value)
        with sdpa_kernel(backends=[fused_kernel]):
            actual = scaled_dot_product_attention(query, key, value)

        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-2)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    def test_cudnn_attention_gqa(self, device):
        batch = 4
        seq_len_q = 512
        seq_len_kv = 1024
        D = 128
        # Sample call to SDPA - GQ
        query = torch.rand(batch, 32, seq_len_q, D, device='cuda', dtype=torch.bfloat16)
        key = torch.rand(batch, 8, seq_len_kv, D, device='cuda', dtype=torch.bfloat16)
        # cuDNN supports h_k != h_v
        value = torch.rand(batch, 4, seq_len_kv, D, device='cuda', dtype=torch.bfloat16)
        with sdpa_kernel([SDPBackend.MATH]):
            output_math = scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)

        with self.assertRaisesRegex(RuntimeError, "No available kernel."):
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                output_cudnn = scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=False)

        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            output_cudnn = scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)

        self.assertEqual(output_math, output_cudnn)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @xfailIf(_cudnn_d256_mixed_head_dim_bprop_unsupported())
    def test_cudnn_attention_d256_heuristic(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim_k, head_dim_v = 32, 16, 256, 64
        seq_len = 640
        q_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        k_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        v_shape = SdpaShape(batch, num_heads, seq_len, head_dim_v)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        def test():
            with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION], set_priority=True):
                actual = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
                actual.backward(torch.randn_like(actual))
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                math_ref = torch.nn.functional.scaled_dot_product_attention(
                    query.contiguous().to(torch.float32),
                    key.contiguous().to(torch.float32),
                    value.contiguous().to(torch.float32),
                    attn_mask=None, dropout_p=0.0, is_causal=False)
            self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

        # cuDNN d_qk=256, d_v=64 bprop is unsupported on the d256 support surface.
        if _cudnn_d256_mixed_head_dim_bprop_unsupported():
            test()
        else:
            with self.assertRaisesRegex(RuntimeError, "No available kernel."):
                test()

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @decorateIf(
        unittest.skip('head_dim=256 cuDNN attention requires SM90 or supported SM10.x with cuDNN > 9.22.0'),
        lambda p: PLATFORM_SUPPORTS_CUDNN_ATTENTION and (not (torch.cuda.get_device_capability() == (10, 7) and (torch.backends.cudnn.version() or 0) <= 92500)) and (not _cudnn_supports_d256_attention()),
    )
    def test_cudnn_attention_dense_d256_sm90_sm10x(self, device):
        cudnn_version = torch.backends.cudnn.version() or 0
        is_unsupported_sm107 = (
            torch.cuda.get_device_capability() == (10, 7)
            and cudnn_version <= 92500
        )
        if not is_unsupported_sm107 and not _cudnn_supports_d256_attention():
            self.skipTest(
                "head_dim=256 cuDNN attention requires SM90 or supported SM10.x with cuDNN > 9.22.0"
            )

        dtype = torch.bfloat16
        batch, num_heads, seq_len, head_dim = 2, 4, 128, 256
        query = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        key = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        value = torch.randn(batch, num_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)

        backends = [SDPBackend.CUDNN_ATTENTION]
        if is_unsupported_sm107:
            backends.extend([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
        with sdpa_kernel(backends=backends, set_priority=is_unsupported_sm107):
            backend = torch._fused_sdp_choice(query, key, value)
            if is_unsupported_sm107:
                self.assertNotEqual(backend, SDPBackend.CUDNN_ATTENTION.value)
            elif backend != SDPBackend.CUDNN_ATTENTION.value:
                self.skipTest("head_dim=256 cuDNN attention requires cuDNN frontend support")
            actual = F.scaled_dot_product_attention(query, key, value)
            actual.backward(torch.randn_like(actual))

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                query.detach().to(torch.float32),
                key.detach().to(torch.float32),
                value.detach().to(torch.float32),
            )

        self.assertEqual(actual, math_ref.to(dtype), atol=1e-3, rtol=1e-2)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    def test_cudnn_attention_d192_heuristic(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim_k, head_dim_v = 32, 16, 192, 128
        seq_len = 640
        q_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        k_shape = SdpaShape(batch, num_heads, seq_len, head_dim_k)
        v_shape = SdpaShape(batch, num_heads, seq_len, head_dim_v)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        def test():
            with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION], set_priority=True):
                actual = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
                actual.backward(torch.randn_like(actual))
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                math_ref = torch.nn.functional.scaled_dot_product_attention(
                    query.contiguous().to(torch.float32),
                    key.contiguous().to(torch.float32),
                    value.contiguous().to(torch.float32),
                    attn_mask=None, dropout_p=0.0, is_causal=False)
            self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

        # head_dim=192 support on SM 9.0 (Hopper) and SM 10.x (Blackwell) requires cuDNN >= 9.11.0 (91100)
        # This is a special case for DeepSeek model dimensions
        if _cudnn_supports_d192_attention():
            test()
        else:
            with self.assertRaisesRegex(RuntimeError, "No available kernel."):
                test()

    def test_flash_attention_rejects_different_dk_dv(self, device):
        q = torch.empty(1, 1, 128, 192, dtype=torch.float16, device=device)
        k = torch.empty_like(q)
        v = torch.empty(1, 1, 128, 128, dtype=torch.float16, device=device)
        params = SDPAParams(q, k, v, None, 0.0, True, False)
        self.assertFalse(can_use_flash_attention(params))

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    def test_fused_attention_different_dk_dv(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim_k, head_dim_v = 32, 16, 128, 64
        q_shape = SdpaShape(batch, num_heads, 1, head_dim_k)
        k_shape = SdpaShape(batch, num_heads, 2, head_dim_k)
        v_shape = SdpaShape(batch, num_heads, 2, head_dim_v)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        # test that we do not dispatch to cuDNN for an unsupported case
        actual = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous().to(torch.float32),
                key.contiguous().to(torch.float32),
                value.contiguous().to(torch.float32),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)


    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @unittest.skipIf(True, "broken as of cuDNN 9.10")
    def test_cudnn_attention_fail_d128(self, device):
        # Test that cuDNN attention dispatching correctly bails out on d > 128
        b, h = 1, 2
        s_q, s_kv = 128, 128
        d_qk, d_v = 128, 144

        q = torch.randn(b, h, s_q, d_qk, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, h, s_kv, d_qk, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, h, s_kv, d_v, device=device, dtype=torch.bfloat16)

        device_cap = torch.cuda.get_device_capability()
        ISSM90 = device_cap == (9, 0)
        ISSM100 = device_cap == (10, 0)
        with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
            if (ISSM90 or ISSM100) and torch.backends.cudnn.version() >= 90501:
                torch.nn.functional.scaled_dot_product_attention(q, k, v)
            else:
                with self.assertRaisesRegex(RuntimeError, "No available kernel."):
                    torch.nn.functional.scaled_dot_product_attention(q, k, v)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @parametrize("shape", [(65536, 1, 4, 8), (1, 65536, 4, 8)])
    def test_cudnn_attention_fail_large_batch_or_num_heads(self, device, shape):
        q = torch.randn(shape, device=device, dtype=torch.float16)
        k = torch.randn(shape, device=device, dtype=torch.float16)
        v = torch.randn(shape, device=device, dtype=torch.float16)
        with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel."):
                torch.nn.functional.scaled_dot_product_attention(q, k, v)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_trivial_output_transpose(self, device):
        # see also: https://github.com/pytorch/pytorch/issues/134001
        x = torch.randn(2, 4, 1, 64, device='cuda', dtype=torch.float16, requires_grad=True)
        x2 = x.transpose(1, 2)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
            o = torch.nn.functional.scaled_dot_product_attention(x2, x2, x2).transpose(1, 2).reshape(2, 64, 4)
        o.backward(o)
        x_cpu = x.clone().cpu().detach()
        x_cpu.requires_grad = True
        x2_cpu = x_cpu.transpose(1, 2)
        o = torch.nn.functional.scaled_dot_product_attention(x2_cpu, x2_cpu, x2_cpu).transpose(1, 2).reshape(2, 64, 4)
        o.backward(o)
        torch.testing.assert_close(x.grad, x_cpu.grad.cuda(), atol=7e-3, rtol=7e-3)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_nonmodulo64seqlen(self, device):
        # see also: https://github.com/pytorch/pytorch/issues/137347
        mask = torch.randint(0, 2, (2, 1, 157, 6404)).to(device="cuda", dtype=torch.bool)
        q = torch.randn(2, 32, 157, 128, device='cuda', dtype=torch.float16, requires_grad=True)
        k = torch.randn(2, 32, 6404, 128, device='cuda', dtype=torch.float16, requires_grad=True)
        v = torch.randn(2, 32, 6404, 128, device='cuda', dtype=torch.float16, requires_grad=True)
        q_cpu = q.detach().clone().cpu()
        k_cpu = k.detach().clone().cpu()
        v_cpu = v.detach().clone().cpu()
        q_cpu.requires_grad = True
        k_cpu.requires_grad = True
        v_cpu.requires_grad = True
        mask_cpu = mask.detach().clone().cpu()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
            out = nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
            )
        out_cpu = nn.functional.scaled_dot_product_attention(
            q_cpu,
            k_cpu,
            v_cpu,
            attn_mask=mask_cpu,
            dropout_p=0.0,
            is_causal=False,
        )

        out.sum().backward()
        out_cpu.sum().backward()

        torch.testing.assert_close(q.grad, q_cpu.grad.cuda(), atol=3e-3, rtol=2e-3)
        torch.testing.assert_close(k.grad, k_cpu.grad.cuda(), atol=3e-3, rtol=2e-3)
        torch.testing.assert_close(v.grad, v_cpu.grad.cuda(), atol=3e-3, rtol=2e-3)

    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_preserves_query_layout(self, device):

        def test_attention(backend: SDPBackend, permute_order: list[list[int]], use_compile: bool):
            torch._dynamo.reset()
            BHSqD = [4, 16, 256, 64]
            BHSkvD = [4, 16, 512, 64]

            shape_q = [BHSqD[idx] for idx in permute_order]
            shape_kv = [BHSkvD[idx] for idx in permute_order]
            reverse = [permute_order.index(idx) for idx in range(4)]
            q = torch.randn(*shape_q, dtype=torch.bfloat16, device='cuda', requires_grad=True).permute(reverse)
            k = torch.randn(*shape_kv, dtype=torch.bfloat16, device='cuda', requires_grad=True).permute(reverse)
            v = torch.randn(*shape_kv, dtype=torch.bfloat16, device='cuda', requires_grad=True).permute(reverse)
            self.assertEqual(q.shape, BHSqD)
            self.assertEqual(k.shape, BHSkvD)
            self.assertEqual(v.shape, BHSkvD)

            def fn(q, k, v):
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v)

            if use_compile:
                fn = torch.compile(fn)

            out = fn(q, k, v)
            self.assertTrue(out.permute(permute_order).is_contiguous())
            out.sum().backward()

        permute_orders = list()
        permutable = [0, 1, 2]
        permute_orders = itertools.permutations(permutable)

        for permute_order in permute_orders:
            for use_compile in [False, True]:
                test_attention(SDPBackend.CUDNN_ATTENTION, list(permute_order) + [3], use_compile)

    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cudnn_attention_broadcast_stride_zero(self, device, dtype):
        # Regression test: Q/K/V with zero strides (broadcast via as_strided)
        # caused alloc_with_matching_layout to produce output with stride[-1] != 1,
        # which cuDNN Frontend rejects.
        N, n_head, L, S, E, Ev = 8, 2, 64, 16, 128, 64
        q = torch.randn(N, n_head, L, E, dtype=dtype, device=device)
        k = torch.randn(N, n_head, S, E, dtype=dtype, device=device)
        v = torch.randn(N, n_head, S, Ev, dtype=dtype, device=device)

        q_bc = torch.as_strided(q, size=q.shape, stride=(0, 0, E, 1))
        k_bc = torch.as_strided(k, size=k.shape, stride=(0, 0, E, 1))
        v_bc = torch.as_strided(v, size=v.shape, stride=(0, 0, Ev, 1))

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = F.scaled_dot_product_attention(q_bc, k_bc, v_bc, is_causal=True)

        self.assertEqual(out.shape, (N, n_head, L, Ev))
        self.assertEqual(out.stride(-1), 1)

        out_ref = F.scaled_dot_product_attention(
            q_bc.contiguous(), k_bc.contiguous(), v_bc.contiguous(), is_causal=True
        )
        torch.testing.assert_close(out, out_ref, atol=3e-3, rtol=3e-3)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @unittest.skipIf(
        not _cudnn_supports_d192_attention(),
        "head_dim=192,d_v=128 requires SM90 or SM10.x with cuDNN >= 9.11.0"
    )
    def test_cudnn_attention_interleaved_layout_compile(self, device):
        """
        Test cudnn attention with interleaved head layout under torch.compile.

        This tests the specific case where query has strides like (B*S*H*D, D, H*D, 1)
        meaning heads are interleaved within the sequence dimension. This layout
        triggered a bug where the C++ alloc_with_matching_layout had an operator
        precedence issue causing stride mismatches between Inductor's meta prediction
        and runtime allocation.
        """
        torch._dynamo.reset()

        B, H, S, D_q, D_v = 1, 128, 512, 192, 128

        q = torch.randn(B, S, H, D_q, dtype=torch.bfloat16, device='cuda').permute(0, 2, 1, 3)
        k = torch.randn(B, S, H, D_q, dtype=torch.bfloat16, device='cuda').permute(0, 2, 1, 3)
        v = torch.randn(B, S, H, D_v, dtype=torch.bfloat16, device='cuda').permute(0, 2, 1, 3)

        self.assertEqual(q.shape, (B, H, S, D_q))
        self.assertEqual(q.stride(1), D_q)
        self.assertEqual(q.stride(2), H * D_q)
        self.assertFalse(q.is_contiguous())

        @torch.compile
        def fn(q, k, v):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)

        out = fn(q, k, v)
        self.assertEqual(out.shape, (B, H, S, D_v))

    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_compiles(self):
        q = torch.randn(2, 8, 1024, 128, dtype=torch.half, device='cuda', requires_grad=True)
        grad = torch.randn_like(q)

        @torch.compile()
        def func():
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
                out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
                out.backward(grad)
            return out

        out = func()

        q_cpu = q.float().cpu().detach().clone()
        q_cpu.requires_grad = True
        grad_cpu = grad.cpu().float()
        out_cpu = torch.nn.functional.scaled_dot_product_attention(q_cpu, q_cpu, q_cpu)
        out_cpu.backward(grad_cpu)
        self.assertEqual(out, out_cpu.cuda().half(), atol=1e-3, rtol=1e-3)
        self.assertEqual(q.grad, q_cpu.grad.cuda().half(), atol=7e-3, rtol=7e-3)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_seqlen1_dropout_heuristic(self):
        q = torch.randn(2, 8, 1, 128, dtype=torch.half, device='cuda', requires_grad=True)
        grad = torch.randn_like(q)

        with torch.nn.attention.sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=0.5)
            out.backward(grad)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @onlyCUDA
    def test_cudnn_attention_seqlen_kv_1(self, device):
        q = torch.randn(2, 8, 16, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(2, 8, 1, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(2, 8, 1, 64, device=device, dtype=torch.bfloat16)
        bwd_params = SDPAParams(q.clone().requires_grad_(True), k, v, None, 0.0, False, False)

        if (torch.backends.cudnn.version() or 0) >= 91400:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v)
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
            self.assertEqual(out, ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
            with torch.no_grad():
                self.assertTrue(torch.backends.cuda.can_use_cudnn_attention(bwd_params))

            # TORCH_CUDNN_SDPA_AVOID_RECOMPILE is cached in a C++ static bool.
            script = f"""
import torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
q = torch.randn(4, 16, 8, 64, device={str(device)!r}, dtype=torch.bfloat16).transpose(1, 2)
k = torch.randn(4, 8, 1, 64, device={str(device)!r}, dtype=torch.bfloat16)
v = torch.randn(4, 8, 1, 64, device={str(device)!r}, dtype=torch.bfloat16)
with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
    torch.testing.assert_close(F.scaled_dot_product_attention(q, k, v), v.expand_as(q), atol=2e-2, rtol=2e-2)
"""
            env = {**os.environ, "TORCH_CUDNN_SDPA_AVOID_RECOMPILE": "1"}
            proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            fwd_params = SDPAParams(q, k, v, None, 0.0, False, False)
            self.assertFalse(torch.backends.cuda.can_use_cudnn_attention(fwd_params))

        self.assertFalse(torch.backends.cuda.can_use_cudnn_attention(bwd_params))

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_low_dropout(self):
        q = torch.randn(2, 8, 128, 128, dtype=torch.half, device='cuda')
        dropout_p = 0.00000000001
        out1 = torch.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=dropout_p)
        out2 = torch.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=0.)
        with self.assertRaisesRegex(AssertionError, "AssertionError not raised"):
            self.assertNotEqual(out1, out2)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_broken_166211(self):
        # https://github.com/pytorch/pytorch/issues/166211#issue-3551350377
        shape = (20, 4, 4, 32)
        scale = 10
        for _ in range(100):
            q = torch.randn(*shape, device='cuda', dtype=torch.bfloat16) * scale
            k = torch.randn(*shape, device='cuda', dtype=torch.bfloat16) * scale
            v = torch.randn(*shape, device='cuda', dtype=torch.bfloat16) * scale
            q.requires_grad = True
            k.requires_grad = True
            v.requires_grad = True

            grad_attn_output = torch.randn(*shape, device='cuda', dtype=torch.bfloat16) * scale

            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
                attn_output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                dq, dk, dv = torch.autograd.grad(outputs=attn_output, inputs=(q, k, v), grad_outputs=grad_attn_output)

            self.assertFalse(dq.isnan().any())
            self.assertFalse(dk.isnan().any())
            self.assertFalse(dv.isnan().any())

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @onlyCUDA
    @unittest.skipIf(not isSM90Device, "requires SM90")
    def test_cudnn_attention_low_lse_bprop_gate_196678(self, device):
        # https://github.com/pytorch/pytorch/issues/196678
        cudnn_version = torch.backends.cudnn.version() or 0

        def can_use(seq_kv, *, is_causal=False, query_requires_grad=True):
            query = torch.randn(
                1, 1, 64, 64,
                device=device,
                dtype=torch.float16,
                requires_grad=query_requires_grad,
            )
            key = torch.randn(1, 1, seq_kv, 64, device=device, dtype=torch.float16, requires_grad=True)
            value = torch.randn(1, 1, seq_kv, 64, device=device, dtype=torch.float16, requires_grad=True)
            params = SDPAParams(query, key, value, None, 0.0, is_causal, False)
            return torch.backends.cuda.can_use_cudnn_attention(params)

        # The affected shape must be rejected before 9.26. Adjacent sequence
        # lengths, causal attention, and forward-only queries remain eligible.
        self.assertEqual(can_use(64), cudnn_version >= 92600)
        self.assertTrue(can_use(63))
        self.assertTrue(can_use(65))
        self.assertTrue(can_use(64, is_causal=True))
        self.assertTrue(can_use(64, query_requires_grad=False))

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @onlyCUDA
    @unittest.skipIf(not isSM90Device, "requires SM90")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("mask_type", ["none", "bool", "float"])
    @parametrize("seq_len", [64, 704])
    def test_cudnn_attention_low_lse_mask_grad_196678(self, device, dtype, mask_type, seq_len):
        # https://github.com/pytorch/pytorch/issues/196678
        head_dim = 64
        shape = (1, 1, seq_len, head_dim)
        q = torch.randn(shape, device=device, dtype=dtype) * 0.1
        k = torch.randn(shape, device=device, dtype=dtype) * 0.1
        v = torch.randn(shape, device=device, dtype=dtype)
        q[..., 0] = 1.0
        k[..., 0] = -120 * math.sqrt(head_dim)
        q.requires_grad_()
        k.requires_grad_()
        v.requires_grad_()
        if mask_type == "none":
            mask = None
        elif mask_type == "bool":
            mask = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool)
        else:
            mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)

        cudnn_version = torch.backends.cudnn.version() or 0
        params = SDPAParams(q, k, v, mask, 0.0, False, False)
        self.assertEqual(
            torch.backends.cuda.can_use_cudnn_attention(params),
            cudnn_version >= 92600,
        )
        backend_context = (
            sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
            if cudnn_version >= 92600
            else contextlib.nullcontext()
        )
        with backend_context:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        grads = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))

        for name, result in zip(("output", "grad_q", "grad_k", "grad_v"), (out, *grads)):
            self.assertTrue(result.isfinite().all(), f"{name} contains non-finite values")

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention is not supported on this system")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("mask_type", ["bool", "additive"])
    @parametrize("seq_len_kv", [2, 127])
    def test_cudnn_attention_short_kv_mask_grad_206817(self, device, dtype, mask_type, seq_len_kv):
        if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)) or not _cudnn_supports_d256_attention():
            self.skipTest("requires SM100/SM103 with cuDNN > 9.22.0")

        q = torch.randn(1, 1, 129, 256, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(1, 1, 128, 256, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        mask = torch.ones(129, 128, device=device, dtype=torch.bool)
        mask[:, 1::2] = False
        if mask_type == "additive":
            mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, float("-inf"))

        def can_use(query, key, value, attn_mask):
            params = SDPAParams(query, key, value, attn_mask, 0.0, False, False)
            return torch.backends.cuda.can_use_cudnn_attention(params)

        short_k = k[..., :seq_len_kv, :]
        short_v = v[..., :seq_len_kv, :]
        short_mask = mask[:, :seq_len_kv]
        backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with sdpa_kernel(backends, set_priority=True):
            if not can_use(q, k, v, None):
                self.skipTest("head_dim=256 cuDNN attention requires cuDNN frontend support")

            self.assertTrue(can_use(q, k, v, mask))
            self.assertTrue(can_use(q, short_k, short_v, None))
            self.assertTrue(can_use(q.detach(), short_k, short_v, short_mask))
            self.assertTrue(can_use(q[..., :128], short_k[..., :128], short_v[..., :128], short_mask))
            with torch.no_grad():
                self.assertTrue(can_use(q, short_k, short_v, short_mask))

            self.assertFalse(can_use(q, short_k, short_v, short_mask))
            self.assertFalse(can_use(q, short_k.detach(), short_v.detach(), short_mask))
            backend = torch._fused_sdp_choice(q, short_k, short_v, short_mask)
            self.assertNotEqual(backend, SDPBackend.CUDNN_ATTENTION.value)
            out = F.scaled_dot_product_attention(q, short_k, short_v, short_mask)
            grads = torch.autograd.grad(out, (q, short_k, short_v), torch.randn_like(out))

        for name, result in zip(("output", "grad_q", "grad_k", "grad_v"), (out, *grads)):
            self.assertTrue(result.isfinite().all(), f"{name} contains non-finite values")

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention is not supported on this system")
    @parametrize("mask_type", ["bool", "additive"])
    @parametrize("seq_len", [128, 770])
    def test_cudnn_attention_fully_masked_query_grad_206817(self, device, mask_type, seq_len):
        if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)) or not _cudnn_supports_d256_attention():
            self.skipTest("requires SM100/SM103 and cuDNN head_dim=256 support")

        dtype = torch.bfloat16
        pad = 64
        q = torch.randn(2, 16, seq_len, 256, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(2, 4, seq_len, 256, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        valid_keys = torch.ones(2, seq_len, dtype=torch.bool, device=device)
        valid_keys[0, :pad] = False
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()[None, None]
        mask = mask & valid_keys[:, None, None, :]
        if mask_type == "additive":
            mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, -torch.inf)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v, mask, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))

        for tensor in (out, dq, dk, dv):
            self.assertTrue(tensor.isfinite().all())
            masked = tensor[0, :, :pad]
            self.assertEqual(masked, torch.zeros_like(masked))
        self.assertTrue(dq[0, :, pad:].count_nonzero().item() > 0)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    def test_cudnn_attention_mask_broken_177842(self):
        # https://github.com/pytorch/pytorch/issues/177842
        q = torch.randn(1, 10, 8, 8, dtype=torch.bfloat16, device='cuda')
        k = torch.randn(1, 10, 1, 8, dtype=torch.bfloat16, device='cuda')
        v = torch.randn(1, 10, 1, 8, dtype=torch.bfloat16, device='cuda')

        attention_mask_custom = torch.zeros(10, 10, dtype=torch.bool).to("cuda")
        attention_mask_custom[:7, :7] = torch.tril(torch.ones(7, 7, dtype=torch.bool), diagonal=0)

        with sdpa_kernel(SDPBackend.MATH):
            attn_output_math = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            attn_output_cudnn = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        self.assertEqual(attn_output_math, attn_output_cudnn, atol=5e-3, rtol=3e-3)

        attention_mask_custom = torch.zeros(10, 10, dtype=torch.bool).to("cuda")
        attention_mask_custom[:7, :7] = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=0)

        with sdpa_kernel(SDPBackend.MATH):
            attn_output_math = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            attn_output_cudnn = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        self.assertEqual(attn_output_math, attn_output_cudnn, atol=5e-3, rtol=3e-3)

        attention_mask_custom = torch.zeros(10, 10, dtype=torch.bool).to("cuda")
        attention_mask_custom[:7, :10] = torch.ones(7, 10, dtype=torch.bool)

        with sdpa_kernel(SDPBackend.MATH):
            attn_output_math = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            attn_output_cudnn = torch.nn.functional.scaled_dot_product_attention(
                query=q.transpose(1, 2),
                key=k.transpose(1, 2),
                value=v.transpose(1, 2),
                attn_mask=attention_mask_custom,
                is_causal=False,
                enable_gqa=True,
            )
        self.assertEqual(attn_output_math, attn_output_cudnn, atol=5e-3, rtol=3e-3)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cudnn Attention is not supported on this system")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("mask_dtype", [torch.float32, None])
    def test_cudnn_attention_attn_mask_dtype(self, device, dtype, mask_dtype):
        # scaled_dot_product_attention accepts an attn_mask that is float32 as well as one matching
        # query's dtype. The cuDNN graph declared the bias with the graph-wide io data type, so an
        # fp32 mask reached cuDNN described as half and was reinterpreted element by element:
        # silently wrong output and gradients. mask_dtype=None is the matched-dtype control.
        #
        # Both dtypes are issued back to back at one shape. They have identical sizes and strides,
        # so before the bias dtype was added to the execution-plan cache key they shared one
        # cached plan and the result depended on which dtype the process saw first.
        batch, num_heads, seq_len, head_dim = 2, 8, 128, 64
        make_tensor = partial(torch.randn, device=device, dtype=dtype, requires_grad=True)
        shape = SdpaShape(batch, num_heads, seq_len, head_dim)
        query, key, value = make_tensor(shape), make_tensor(shape), make_tensor(shape)
        mask = torch.randn(batch, 1, seq_len, seq_len, device=device, dtype=dtype)
        if mask_dtype is None:
            masks = (mask,)   # control: the matched-dtype path must stay correct
        else:
            # the same logical mask in the other dtype, with identical sizes and strides, so
            # before the dtype entered the key these two shared one cached plan. Alternate them
            # so both orders are exercised regardless of the order pytest runs the variants in.
            other = mask.to(mask_dtype)
            self.assertEqual(mask.stride(), other.stride())
            masks = (mask, other, mask, other)

        atol, rtol = (5e-3, 5e-3) if dtype == torch.float16 else (2e-2, 2e-2)
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)

        for m in masks:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=m)
            self.assertTrue(out.isfinite().all(), f"non-finite output for a {m.dtype} mask")
            self.assertEqual(out, ref, atol=atol, rtol=rtol, msg=f"wrong result for a {m.dtype} mask")

        # autograd.grad is intentionally outside the sdpa_kernel context: the backward op is fixed
        # by the autograd node recorded during the forward, so it still dispatches to
        # _scaled_dot_product_cudnn_attention_backward.
        grad_out = torch.randn_like(out)
        grads = torch.autograd.grad(out, (query, key, value), grad_out)
        grads_ref = torch.autograd.grad(ref, (query, key, value), grad_out)
        for grad, grad_ref in zip(grads, grads_ref):
            self.assertTrue(grad.isfinite().all())
            self.assertEqual(grad, grad_ref, atol=4 * atol, rtol=4 * rtol)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("mask_dim", [1, 2, 3, 4])
    def test_mem_efficient_attention_mask_variants(self, device, mask_dim: list[int]):
        dtype = torch.float16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim = 8, 8, 64
        seq_len_q, seq_len_kv = 64, 15
        query = make_tensor(SdpaShape(batch, num_heads, seq_len_q, head_dim))
        kv_shape = SdpaShape(batch, num_heads, seq_len_kv, head_dim)
        key, value = make_tensor(kv_shape), make_tensor(kv_shape)

        if mask_dim == 1:
            mask = torch.randn((seq_len_kv,), device=device, dtype=dtype)
        elif mask_dim == 2:
            mask = torch.randn((seq_len_q, seq_len_kv), device=device, dtype=dtype)
        elif mask_dim == 3:
            mask = torch.randn((num_heads, seq_len_q, seq_len_kv), device=device, dtype=dtype)
        elif mask_dim == 4:
            mask = torch.randn((batch, num_heads, seq_len_q, seq_len_kv), device=device, dtype=dtype)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, mask)
        out.sum().backward()

    @tf32_off()
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_mem_eff_attention_mask_only_requires_grad(self, device):
        torch.manual_seed(0)
        query, key, value = (torch.randn((1, 1, 64, 16), device=device) for _ in range(3))
        mask = torch.randn((1, 1, 64, 64), device=device)

        actual_mask = mask.detach().clone().requires_grad_()
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = F.scaled_dot_product_attention(query, key, value, actual_mask)
        actual.sum().backward()
        torch.accelerator.synchronize()

        expected_mask = mask.detach().clone().requires_grad_()
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(query, key, value, expected_mask)
        expected.sum().backward()

        self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(actual_mask.grad, expected_mask.grad, atol=1e-5, rtol=1e-5)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("mask_factory", ["ones", "new_ones"])
    def test_mem_efficient_attention_vmap_attn_mask(self, device, mask_factory: str):
        """Exercise vmap masking through the fused memory-efficient SDPA batch rule."""
        batch, vmap_batch, num_heads, seq_len, embed_dim = 2, 8, 2, 4, 64
        x = torch.randn(
            batch,
            vmap_batch,
            seq_len,
            embed_dim,
            device=device,
            requires_grad=True,
        )

        def run_attention(x):
            qkv = x.view(batch, seq_len, num_heads, embed_dim // num_heads).transpose(1, 2)
            if mask_factory == "new_ones":
                attn_mask = x.new_ones(seq_len, seq_len, dtype=torch.bool)
            else:
                attn_mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
            out = F.scaled_dot_product_attention(qkv, qkv, qkv, attn_mask=attn_mask)
            return out.transpose(1, 2).contiguous().view(batch, seq_len, embed_dim)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = torch.vmap(run_attention, in_dims=1, out_dims=1)(x)
            expected = torch.stack([run_attention(x[:, i]) for i in range(vmap_batch)], dim=1)
        actual_grad = torch.autograd.grad(actual.sum(), x)[0]
        expected_grad = torch.autograd.grad(expected.sum(), x)[0]
        self.assertEqual(actual, expected)
        self.assertEqual(actual_grad, expected_grad)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_mem_efficient_attention_vmap_attn_mask_only(self, device):
        """Exercise vmap when only the SDPA attention mask is batched."""
        vmap_batch, batch, num_heads, seq_len, head_dim = 8, 2, 2, 4, 32
        query = torch.randn(batch, num_heads, seq_len, head_dim, device=device)
        attn_masks = torch.randn(
            vmap_batch, seq_len, seq_len, device=device, requires_grad=True
        )

        def run_attention(attn_mask):
            return F.scaled_dot_product_attention(query, query, query, attn_mask=attn_mask)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = torch.vmap(run_attention)(attn_masks)
            expected = torch.stack([run_attention(attn_masks[i]) for i in range(vmap_batch)])
        actual_grad = torch.autograd.grad(actual.sum(), attn_masks)[0]
        expected_grad = torch.autograd.grad(expected.sum(), attn_masks)[0]
        self.assertEqual(actual, expected)
        self.assertEqual(actual_grad, expected_grad)

    @skipIfXpu(msg="torch-xpu-ops/issues/4813")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @setSdpaBackendsToDefaultFinally
    def test_mem_efficient_attention_vmap_gqa_backward(self, device):
        """Exercise GQA backward with a per-query-head mask under vmap."""
        if TEST_WITH_ROCM:
            # TODO: Enable GQA/MQA for CK backend
            torch.backends.cuda.preferred_rocm_fa_library("aotriton")
        vmap_batch, batch, num_query_heads, num_kv_heads = 3, 2, 6, 2
        make_tensor = partial(
            torch.randn,
            vmap_batch,
            batch,
            device=device,
            requires_grad=True,
        )
        query = make_tensor(num_query_heads, 7, 32)
        key = make_tensor(num_kv_heads, 11, 32)
        value = make_tensor(num_kv_heads, 11, 24)
        attn_mask = make_tensor(num_query_heads, 7, 11)
        grad_out = torch.randn(
            vmap_batch, batch, num_query_heads, 7, 24, device=device
        )

        def run_attention(query, key, value, attn_mask):
            return F.scaled_dot_product_attention(
                query, key, value, attn_mask, enable_gqa=True
            )

        inputs = (query, key, value, attn_mask)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = torch.vmap(run_attention)(*inputs)
            expected = torch.stack(
                [
                    run_attention(query[i], key[i], value[i], attn_mask[i])
                    for i in range(vmap_batch)
                ]
            )
        actual_grads = torch.autograd.grad(actual, inputs, grad_out)
        expected_grads = torch.autograd.grad(expected, inputs, grad_out)

        self.assertEqual(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertEqual(actual_grad, expected_grad, atol=1e-4, rtol=1e-4)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("dtype", [torch.float, torch.float16])
    def test_mem_eff_attention_non_contiguous_mask(self, device, dtype):
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim = 8, 8, 64
        seq_len_q, seq_len_kv = 64, 16
        query = make_tensor(SdpaShape(batch, num_heads, seq_len_q, head_dim))
        kv_shape = SdpaShape(batch, num_heads, seq_len_kv, head_dim)
        key, value = make_tensor(kv_shape), make_tensor(kv_shape)
        mask = torch.randn((batch, num_heads, seq_len_q, seq_len_kv), device=device, dtype=dtype)
        mask = torch.as_strided(mask, (batch, num_heads, seq_len_q, seq_len_kv), (0, 0, 0, 1))
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, mask)
        out.sum().backward()

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("dtype", [torch.float, torch.float16])
    @decorateIf(
        unittest.skip('This test requires substantial GPU memory.'),
        lambda p: _device_memory_capacity(p['device']) < 80 * 2 ** 30,
    )
    def test_mem_eff_attention_long_sequence_mask(self, device, dtype):
        if torch.accelerator.get_memory_info()[1] < 80 * 2**30:
            self.skipTest("This test requires substantial GPU memory.")
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, head_dim = 1, 32, 64
        seq_len_q, seq_len_kv = 8192, 8192
        query = make_tensor(SdpaShape(batch, num_heads, seq_len_q, head_dim))
        kv_shape = SdpaShape(batch, num_heads, seq_len_kv, head_dim)
        key, value = make_tensor(kv_shape), make_tensor(kv_shape)
        mask = torch.randn((batch, num_heads, seq_len_q, seq_len_kv), device=device, dtype=dtype)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, mask)
        out.sum().backward()

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_mem_eff_attention_non_contig_mask_bug(self, device):
        # Without the fix this produces `AssertionError: assert 0.07352933287620544 < 1e-07`
        # Shapes taken from repro
        query_size = (3, 16, 1, 128)
        query_strides = (2304, 128, 2048, 1)
        key_size = (3, 16, 14, 128)
        key_strides = (3584, 0, 256, 1)
        value_size = (3, 16, 14, 128)
        value_strides = (3584, 0, 256, 1)
        attention_mask_size = (3, 1, 1, 14)
        attn_mask_strides = (14, 14, 14, 1)

        # Calculate the number of elements needed for each tensor
        query_num_elements = max(size * stride for size, stride in zip(query_size, query_strides))
        key_num_elements = max(size * stride for size, stride in zip(key_size, key_strides))
        value_num_elements = max(size * stride for size, stride in zip(value_size, value_strides))
        attention_mask_num_elements = max(size * stride for size, stride in zip(attention_mask_size, attn_mask_strides))

        # Create the tensors with the specified sizes and strides
        query = torch.randn(query_num_elements, device=device).as_strided(query_size, query_strides)
        key = torch.randn(key_num_elements, device=device).as_strided(key_size, key_strides)
        value = torch.randn(value_num_elements, device=device).as_strided(value_size, value_strides)
        bias = torch.randn(attention_mask_num_elements, device=device).as_strided(attention_mask_size, attn_mask_strides)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, bias)
            out_contig = F.scaled_dot_product_attention(query, key, value, bias.contiguous())

        max_diff = (out - out_contig).abs().mean()
        self.assertTrue(max_diff.item() < 1e-7)

    @unittest.skipIf(not PLATFORM_FUSED_ATTENTION_SUPPORTS_HDIM512, "hdim=512 fused attention is unsupported.")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_mem_eff_attention_single_query_tail_mask(self, device):
        seq_len, num_heads, head_dim = 289, 16, 512
        make_tensor = partial(torch.randn, device=device, dtype=torch.bfloat16)
        query = make_tensor(1, seq_len, num_heads, head_dim).transpose(1, 2)
        key = make_tensor(seq_len, head_dim).expand(1, num_heads, -1, -1)
        value = make_tensor(seq_len, head_dim).expand(1, num_heads, -1, -1)
        mask = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).tril()[None, None]

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(query, key, value, mask, scale=1.0)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = F.scaled_dot_product_attention(query, key, value, mask, scale=1.0)

        self.assertEqual(actual, expected, atol=2e-2, rtol=2e-2)

    @unittest.skipIf(not PLATFORM_FUSED_ATTENTION_SUPPORTS_HDIM512, "hdim=512 fused attention is unsupported.")
    @unittest.skipIf(not PLATFORM_SUPPORTS_BF16 or TEST_XPU, "bfloat16 requires SM80 or later")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @unittest.skipIf(not PLATFORM_SUPPORTS_BF16 or TEST_XPU, "bfloat16 requires SM80 or later")
    @parametrize("kv_len,num_heads,is_causal", [(289, 40, False), (400, 16, True)])
    def test_mem_eff_attention_single_query_tail(self, device, kv_len, num_heads, is_causal):
        # head_dim > 128 gives 32 queries per block, so 289 queries leave a single-query
        # tail block, which iterates over heads instead of queries: 40 heads reach a
        # second head block, and the causal case must still bound keys at the tail
        # row's own diagonal.
        q_len, head_dim = 289, 512
        make_tensor = partial(torch.randn, device=device, dtype=torch.bfloat16)
        query = make_tensor(1, q_len, num_heads, head_dim).transpose(1, 2)
        key = make_tensor(kv_len, head_dim).expand(1, num_heads, -1, -1)
        value = make_tensor(kv_len, head_dim).expand(1, num_heads, -1, -1)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(query, key, value, is_causal=is_causal, scale=1.0)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = F.scaled_dot_product_attention(query, key, value, is_causal=is_causal, scale=1.0)

        self.assertEqual(actual, expected, atol=2e-2, rtol=2e-2)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @unittest.skipIf(not PLATFORM_SUPPORTS_BF16 or TEST_XPU, "bfloat16 requires SM80 or later")
    def test_mem_eff_attention_dropout_rng_offset_no_wraparound(self, device):
        # num_queries * num_keys == 2^32, which wraps a 32-bit offset so that head 1
        # replays head 0's mask. Inputs are identical per head, so a shared mask shows
        # up as identical outputs.
        seq_len, num_heads, head_dim = 1 << 16, 2, 64
        base = torch.randn(1, 1, seq_len, head_dim, device=device, dtype=torch.bfloat16)
        query, key, value = (base.expand(1, num_heads, -1, -1).contiguous().requires_grad_() for _ in range(3))

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.5, scale=1.0)

        self.assertFalse(torch.equal(out[0, 0], out[0, 1]))

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @unittest.skipIf(not PLATFORM_SUPPORTS_BF16 or TEST_XPU, "bfloat16 requires SM80 or later")
    def test_mem_eff_attention_dropout_single_query_tail(self, device):
        # The tail remap makes rows heads while the RNG offset still treats them as
        # queries, so head h's tail row would replay head 1's row h - 1. kv_len == 1
        # makes each output element either zero or v/(1 - p), exposing the mask.
        q_len, kv_len, num_heads, head_dim = 65, 1, 32, 64
        make_tensor = partial(torch.randn, device=device, dtype=torch.bfloat16)
        query = make_tensor(1, num_heads, q_len, head_dim)
        key = make_tensor(kv_len, head_dim).expand(1, num_heads, -1, -1)
        value = make_tensor(kv_len, head_dim).expand(1, num_heads, -1, -1)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.5, scale=1.0)

        tail_row = out[0, 1:, q_len - 1, 0]
        head_one_rows = out[0, 1, : num_heads - 1, 0]
        self.assertFalse(torch.equal(tail_row, head_one_rows))

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_mem_eff_attention_save_on_cpu_unaligned_bias_stride(self, device):
        dtype = torch.float16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=True)
        batch, num_heads, seq_len_q, seq_len_kv, head_dim = 1, 8, 1, 361, 64
        query = make_tensor(SdpaShape(batch, num_heads, seq_len_q, head_dim))
        kv_shape = SdpaShape(batch, num_heads, seq_len_kv, head_dim)
        key, value = make_tensor(kv_shape), make_tensor(kv_shape)
        attn_mask = torch.randn((batch, 1, seq_len_q, seq_len_kv), device=device, dtype=dtype, requires_grad=True)
        self.assertEqual(attn_mask.stride(1), 361)
        ref_query = query.detach().clone().requires_grad_()
        ref_key = key.detach().clone().requires_grad_()
        ref_value = value.detach().clone().requires_grad_()
        ref_attn_mask = attn_mask.detach().clone().requires_grad_()

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            ref_out = F.scaled_dot_product_attention(ref_query, ref_key, ref_value, ref_attn_mask)
            ref_out.sum().backward()
            with torch.autograd.graph.save_on_cpu():
                out = F.scaled_dot_product_attention(query, key, value, attn_mask)
        out.sum().backward()

        self.assertEqual(out, ref_out)
        for actual, expected in (
            (query.grad, ref_query.grad),
            (key.grad, ref_key.grad),
            (value.grad, ref_value.grad),
            (attn_mask.grad, ref_attn_mask.grad),
        ):
            self.assertEqual(actual, expected)

    @skipIfXpu(msg="Not target, torch-xpu-ops/issues/4117")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Fused SDPA was not built for this system")
    def test_singelton_head_dim_stride_ne_1(self, device):
        query = torch.tensor([[[[1, 2]]]], dtype=torch.float16, device=device)
        query = query.transpose(-1, -2)
        key = torch.tensor([[[[1]]]], dtype=torch.float16, device=device)
        value = torch.tensor([[[[1]]]], dtype=torch.float16, device=device)

        with torch.backends.cuda.sdp_kernel(enable_math=False, enable_flash=True, enable_mem_efficient=False):
            scaled_dot_product_attention(query, key, value)

    @decorateIf(
        skipIfCppFakeTensor("no nested tensor support"),
        lambda p: p["type"] == "nested",
    )
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("type", ["dense", "nested"])
    @parametrize("is_contiguous", [True, False])
    @decorateIf(
        unittest.skip('https://github.com/intel/torch-xpu-ops/issues/3133'),
        lambda p: torch.device(p['device']).type == 'xpu' and p['type'] == 'nested' and (not p['is_contiguous']),
    )
    def test_scaled_dot_product_attention_fused_kernels_packed(self, device, type: str, is_contiguous: bool):
        if torch.device(device).type == "xpu" and type == "nested" and not is_contiguous:
            self.skipTest("https://github.com/intel/torch-xpu-ops/issues/3133")
        make_tensor = partial(rand_sdpa_tensor, type=type, device=device, dtype=torch.float16, packed=True)

        batch_size, seq_len, num_heads, head_dim = 32, 64, 16, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)

        # Test Packed
        qkv = make_tensor(shape)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if is_contiguous:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous(), key.contiguous(), value.contiguous(),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous(), atol=2e-3, rtol=1e-2)

    @skipIfCppFakeTensor("no nested tensor support")
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "Fused SDPA was not built for this system")
    @unittest.skipIf("TORCH_CUDNN_SDPA_NESTED_TENSOR_ENABLED" not in os.environ, "cuDNN Nested Tensor support not enabled")
    @parametrize("type", ["nested"])
    @parametrize("is_contiguous", [True, False])
    def test_scaled_dot_product_attention_cudnn_nested(self, device, type: str, is_contiguous: bool):
        make_tensor = partial(rand_sdpa_tensor, type=type, device=device, dtype=torch.float16, packed=True)

        batch_size, seq_len, num_heads, head_dim = 8, 64, 16, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)

        # Test Packed
        qkv = make_tensor(shape)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if is_contiguous:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous(), key.contiguous(), value.contiguous(),
                attn_mask=None, dropout_p=0.0, is_causal=False)
        self.assertEqual(actual.contiguous(), math_ref.contiguous(), atol=2e-3, rtol=1e-2)

    @decorateIf(
        skipIfCppFakeTensor("no nested tensor support"),
        lambda p: p["type"] == "nested",
    )
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("type", ["dense",] if TEST_XPU else ["dense", "nested"])  # https://github.com/intel/torch-xpu-ops/issues/3132
    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if
                 PLATFORM_SUPPORTS_FLASH_ATTENTION else [SDPBackend.EFFICIENT_ATTENTION])
    def test_scaled_dot_product_attention_fused_kernels_packed_accuracy(self, device, type: str, fused_kernel: SDPBackend):
        def rand_nt(shape):
            batch, seq_len, num_heads, head_dim = shape
            tensors = [6 * torch.rand((seq_len, 3 * num_heads * head_dim), device=device, dtype=torch.float32) - 3
                       for _ in range(batch)]
            return (torch.nested.nested_tensor(tensors, device=device, dtype=torch.float32),
                    torch.nested.nested_tensor(tensors, device=device, dtype=torch.float16))

        def rand_tensor(shape):
            batch, seq_len, num_heads, head_dim = shape
            tensor = 6 * torch.rand((batch, seq_len, 3 * num_heads * head_dim), device=device, dtype=torch.float32) - 3
            return tensor, tensor.to(dtype=torch.float16)

        batch_size, seq_len, num_heads, head_dim = 16, 8, 4, 64
        shape = (batch_size, seq_len, num_heads, head_dim)

        # Test Packed
        qkv, qkv_low_precision = rand_tensor(shape) if type == "dense" else rand_nt(shape)
        query, key, value = qkv.chunk(3, dim=-1)
        query_lp, key_lp, value_lp = qkv_low_precision.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        query_lp = query_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key_lp = key_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value_lp = value_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        with sdpa_kernel(backends=[fused_kernel]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query_lp, key_lp, value_lp, attn_mask=None, dropout_p=0.0, is_causal=False)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref_lp = torch.nn.functional.scaled_dot_product_attention(
                query_lp.contiguous(), key_lp.contiguous(), value_lp.contiguous(),
                attn_mask=None, dropout_p=0.0, is_causal=False)

            math_query = query.contiguous()
            math_key = key.contiguous()
            math_value = value.contiguous()

            math_ref = torch.nn.functional.scaled_dot_product_attention(
                math_query, math_key, math_value, attn_mask=None, dropout_p=0.0, is_causal=False)

        actual_test = actual
        math_ref_test = math_ref
        math_ref_lp_test = math_ref_lp

        if actual_test.is_nested:
            actual_test = torch.nested.to_padded_tensor(actual_test.contiguous(), padding=0.0)
            math_ref_test = torch.nested.to_padded_tensor(math_ref_test, padding=0.0)
            math_ref_lp_test = torch.nested.to_padded_tensor(math_ref_lp_test, padding=0.0)

        actual_test = actual_test.to(dtype=torch.float32).contiguous()
        math_ref_test = math_ref_test.to(dtype=torch.float32).contiguous()
        math_ref_lp_test = math_ref_lp_test.to(dtype=torch.float32).contiguous()

        self.assertEqual(math_ref_test, math_ref_lp_test, atol=8e-3, rtol=7e-3)
        self.assertEqual(actual_test, math_ref_test, atol=7e-3, rtol=7e-3)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Efficient Attention was not built for this system")
    @parametrize("contiguous_inputs", [True, False])
    @parametrize("is_causal", [True, False])
    def test_sdp_mem_efficient_grad_against_math(self, device, contiguous_inputs: bool, is_causal: bool):
        batch_size, seq_len, num_heads, head_dim = 4, 4, 2, 16
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device,
                              dtype=torch.float64, requires_grad=True, packed=True)

        qkv = make_tensor(SdpaShape(batch_size, num_heads, seq_len, head_dim))
        qkv_lp = qkv.detach().clone().to(torch.float32).requires_grad_()

        query, key, value = qkv.chunk(3, dim=-1)
        query_lp, key_lp, value_lp = qkv_lp.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        query_lp = query_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key_lp = key_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value_lp = value_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if contiguous_inputs:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

            query_lp = query_lp.contiguous()
            key_lp = key_lp.contiguous()
            value_lp = value_lp.contiguous()

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            out = torch.nn.functional.scaled_dot_product_attention(query, key, value, None, 0.0, is_causal)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out_lp = torch.nn.functional.scaled_dot_product_attention(
                query_lp, key_lp, value_lp, None, 0.0, is_causal)

        rand_upward = torch.rand_like(out)
        rand_upward_lp = rand_upward.to(torch.float32)

        out.backward(rand_upward)
        out_lp.backward(rand_upward_lp)

        # Cast up and compare
        self.assertEqual(qkv.grad, qkv_lp.grad.to(torch.float64), atol=1e-5, rtol=1e-5)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Flash Attention was not built for this system")
    @parametrize("contiguous_inputs", [True, False])
    @parametrize("is_causal", [True, False])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_sdp_flash_attention_grad_against_math(self, device, contiguous_inputs: bool, is_causal: bool, dtype: torch.dtype):
        batch_size, seq_len, num_heads, head_dim = 4, 4, 2, 16
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device,
                              dtype=torch.float64, requires_grad=True, packed=True)

        qkv = make_tensor(SdpaShape(batch_size, num_heads, seq_len, head_dim))
        qkv_lp = qkv.detach().clone().to(dtype).requires_grad_()

        query, key, value = qkv.chunk(3, dim=-1)
        query_lp, key_lp, value_lp = qkv_lp.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        query_lp = query_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key_lp = key_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value_lp = value_lp.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if contiguous_inputs:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

            query_lp = query_lp.contiguous()
            key_lp = key_lp.contiguous()
            value_lp = value_lp.contiguous()

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            out = torch.nn.functional.scaled_dot_product_attention(query, key, value, None, 0.0, is_causal)

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            out_lp = torch.nn.functional.scaled_dot_product_attention(
                query_lp, key_lp, value_lp, None, 0.0, is_causal)

        rand_upward = torch.rand_like(out)
        rand_upward_lp = rand_upward.to(dtype)

        out.backward(rand_upward)
        out_lp.backward(rand_upward_lp)

        # Cast up and compare
        # Since we are doing the compute on fp16 we have to bump the tolerance
        # Bump down the tolerance for blfoat16
        atol = 7e-4 if dtype == torch.float16 else 7e-3
        rtol = 7e-4 if dtype == torch.float16 else 7e-3
        if TEST_WITH_ROCM:
            atol = 9e-4 if dtype == torch.float16 else 9e-3
        self.assertEqual(qkv.grad, qkv_lp.grad.to(torch.float64), atol=atol, rtol=rtol)

    @decorateIf(
        skipIfCppFakeTensor("no nested tensor support"),
        lambda p: p["type"] == "nested",
    )
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Platform does not support fused SDPA")
    @skipIfXpu(msg="XPU SDPA choice differs: nested requires_grad stays on math and dense inputs land on overrideable")
    @parametrize("type", ["dense", "nested"])
    def test_fused_sdp_choice(self, device, type: str):
        batch_size, seq_len, num_heads, head_dim = 2, 128, 8, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)
        make_tensor = partial(rand_sdpa_tensor, device=device, dtype=torch.float16, packed=True, requires_grad=True)

        qkv = make_tensor(shape, type=type)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        device_capability = None
        if "cuda" in str(device):
            device_capability = torch.cuda.get_device_capability()
        prefer_cudnn = "TORCH_CUDNN_SDPA_PREFERRED" not in os.environ or bool(os.environ["TORCH_CUDNN_SDPA_PREFERRED"])
        # cuDNN prioritization requires cuDNN > 9.15.0 (91500) per sdp_utils.cpp:83
        cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 0
        is_hopper_or_newer = device_capability and (device_capability[0] == 9 or device_capability[0] == 10)
        prefer_cudnn = prefer_cudnn and is_hopper_or_newer and cudnn_version > 91500

        # cuDNN is enabled by default on SM 9.0/10.0 with cuDNN > 9.15.0 (per #169849)
        # For older cuDNN versions or other architectures, Flash Attention is preferred
        if type != "nested" and PLATFORM_SUPPORTS_CUDNN_ATTENTION and prefer_cudnn:
            self.assertEqual(torch._fused_sdp_choice(query, key, value), SDPBackend.CUDNN_ATTENTION.value)
        elif PLATFORM_SUPPORTS_FLASH_ATTENTION:
            self.assertEqual(torch._fused_sdp_choice(query, key, value), SDPBackend.FLASH_ATTENTION.value)
        elif type != "nested" and PLATFORM_SUPPORTS_CUDNN_ATTENTION and not prefer_cudnn:  # e.g., we're on Windows
            self.assertEqual(torch._fused_sdp_choice(query, key, value), SDPBackend.EFFICIENT_ATTENTION.value)
            with sdpa_kernel(backends=[SDPBackend.CUDNN_ATTENTION]):
                self.assertEqual(torch._fused_sdp_choice(query, key, value), SDPBackend.CUDNN_ATTENTION.value)
        else:
            self.assertEqual(torch._fused_sdp_choice(query, key, value), SDPBackend.EFFICIENT_ATTENTION.value)

        # Change dtype to float32 so that efficient attention should get chosen
        make_tensor = partial(rand_sdpa_tensor, device=device, dtype=torch.float32, packed=True)

        qkv = make_tensor(shape, type=type)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if torch._fused_sdp_choice(query, key, value) != SDPBackend.EFFICIENT_ATTENTION.value:
            raise AssertionError("expected EFFICIENT_ATTENTION backend")

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Platform does not support fused SDPA")
    @skipIfXpu(msg="XPU backend selection priority differs; tracked in torch-xpu-ops")
    @parametrize("warn_only", [True, False])
    def test_sdp_choice_with_determinism(self, device, warn_only):
        batch_size, seq_len, num_heads, head_dim = 1, 64, 8, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=torch.float32, packed=False)
        query, key, value = make_tensor(shape), make_tensor(shape), make_tensor(shape)

        with use_deterministic_algorithims(True, warn_only=warn_only):
            with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                if torch._fused_sdp_choice(query, key, value) != SDPBackend.EFFICIENT_ATTENTION.value:
                    raise AssertionError("expected EFFICIENT_ATTENTION backend")

    @xfailIfNoAcceleratorTriton
    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN Attention is not supported on this system")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Platform does not support fused SDPA")
    @parametrize("use_compile", [True, False])
    def test_fused_sdp_priority_order(self, device, use_compile):
        @torch.compile
        def compiled_func(order):
            with sdpa_kernel(order, set_priority=True):
                out = scaled_dot_product_attention(q, q, q)
            return out

        q = torch.randn(64, 8, 1024, 64, dtype=torch.half, device='cuda')
        default_order = torch._C._get_sdp_priority_order()
        orders = [[SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION],
                  [SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
                  [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
                  [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]]
        import time
        times = list()
        for order in orders:
            if use_compile:
                compiled_func(order)
            else:
                with sdpa_kernel(order, set_priority=True):
                    scaled_dot_product_attention(q, q, q)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if use_compile:
                compiled_func(order)
            else:
                with sdpa_kernel(order, set_priority=True):
                    scaled_dot_product_attention(q, q, q)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)
        self.assertTrue(times[0] < times[1], "expected cuDNN SDPA to be faster than Math backend.")
        self.assertTrue(times[1] > times[2], "expected Eff Attn backend to faster than Math backend.")
        self.assertTrue(times[3] < times[2], "expected Flash Attn backend to faster than Math backend.")
        self.assertTrue(times[0] < times[2], "expected cuDNN Attn backend to faster than Eff Attn backend.")
        reset_order = torch._C._get_sdp_priority_order()
        self.assertEqual(default_order, reset_order, "expected SDPA context manager to reset priority order.")

    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("fused_kernel", PLATFORM_SPECIFIC_SDPA)
    @parametrize("warn_only", [True, False])
    @decorateIf(
        unittest.skip('XPU determinism warning behavior differs; tracked in torch-xpu-ops'),
        lambda p: torch.device(p['device']).type == 'xpu' and (not (p['fused_kernel'] == SDPBackend.EFFICIENT_ATTENTION and (not p['warn_only']))),
    )
    def test_fused_backwards_throws_determinism_warning(self, device, warn_only, fused_kernel):
        if torch.device(device).type == "xpu" and not (fused_kernel == SDPBackend.EFFICIENT_ATTENTION and not warn_only):
            self.skipTest("XPU determinism warning behavior differs; tracked in torch-xpu-ops")
        batch_size, seq_len, num_heads, head_dim = 1, 64, 8, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=torch.float16, packed=False, requires_grad=True)
        query, key, value = make_tensor(shape), make_tensor(shape), make_tensor(shape)

        kernel_name = "Memory Efficient attention" if fused_kernel == SDPBackend.EFFICIENT_ATTENTION else \
            "Flash Attention" if fused_kernel == SDPBackend.FLASH_ATTENTION else "cuDNN Attention"
        warning_context = (
            self.assertWarnsRegex(
                UserWarning,
                f"{kernel_name} defaults to a non-deterministic algorithm.",
            )
            if warn_only
            else contextlib.nullcontext()
        )
        with use_deterministic_algorithims(True, warn_only=warn_only):
            with sdpa_kernel(backends=[fused_kernel]):
                with warning_context:
                    if warn_only or fused_kernel != SDPBackend.CUDNN_ATTENTION:
                        torch.nn.functional.scaled_dot_product_attention(query, key, value).sum().backward()
                    else:
                        # cuDNN attention has no deterministic fallback
                        self.assertRaises(RuntimeError, lambda:
                                          torch.nn.functional.scaled_dot_product_attention(query, key, value).sum().backward())

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Platform does not support fused SDPA")
    @parametrize("sdpa_backend", ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"])
    @setSdpaBackendsToDefaultFinally
    def test_mem_eff_backwards_determinism(self, device, sdpa_backend):
        # CK mem-efficient attention is fp16/bf16 only, so the fp32 this test has
        # always used would be rejected before reaching the CK backward.
        dtype = torch.bfloat16 if sdpa_backend == "ck" else torch.float32
        if TEST_WITH_ROCM:
            # AOTriton's fp32 forward is not run-to-run deterministic on gfx950.
            if dtype == torch.float32 and isRocmArchAnyOf(MI350_ARCH):
                self.skipTest("AOTriton's fp32 forward is not deterministic on gfx950")
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)
        # Without deterministic mode this shape uses num_splits_key > 1, whose grad_q accumulation order is racy
        shape = (1, 1, 4096, 64)
        query, key, value = (torch.rand(shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
        upward_grad = torch.rand(shape, device=device, dtype=dtype)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]), use_deterministic_algorithims(True, warn_only=False):
            out = F.scaled_dot_product_attention(query, key, value)
            expected = torch.autograd.grad(out, (query, key, value), upward_grad)
            for _ in range(20):
                out = F.scaled_dot_product_attention(query, key, value)
                self.assertEqual(torch.autograd.grad(out, (query, key, value), upward_grad), expected, atol=0, rtol=0)

    # verified passing successfully on H100
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support SDPA")
    @unittest.skipIf(IS_JETSON, "causing sigkill on Jetson")
    @parametrize("batch_size", [1, 8])
    @parametrize(
        "seq_len_q",
        [8, 103, 1024, 2048] if MEM_EFF_CAPABILITY_MATCHES_SM80 else [4, 8, 256, 512],
    )
    @parametrize(
        "seq_len_k",
        [8, 103, 1024, 2048] if MEM_EFF_CAPABILITY_MATCHES_SM80 else [4, 8, 256, 512],
    )
    @parametrize(
        "head_dim",
        [8, 16, 96, 128] if MEM_EFF_CAPABILITY_MATCHES_SM80 and not isSM120Device else [8, 16, 32, 64],
    )
    @parametrize("is_causal", [False, True])
    @parametrize("dropout_p", [0.0, 0.22])
    @parametrize(
        "dtype",
        (
            [torch.float16, torch.bfloat16, torch.float32]
            if MEM_EFF_CAPABILITY_MATCHES_SM80
            else [torch.float16, torch.float32]
        ),
    )
    @parametrize("scale", [None, "l1"])
    @tf32_enabled()
    @decorateIf(
        unittest.skip('Reference implementation OOM'),
        lambda p: max(p['seq_len_q'], p['seq_len_k']) >= 2048 and _device_memory_capacity(p['device']) < 40 * 2 ** 30,
    )
    def test_mem_efficient_attention_vs_math_ref_grads(self, device, batch_size: int, seq_len_q: int, seq_len_k: int,
                                                       head_dim: int, is_causal: bool, dropout_p: float, dtype: torch.dtype,
                                                       scale: str):
        if max(seq_len_q, seq_len_k) >= 2048 and torch.accelerator.get_memory_info()[1] < 40 * 2**30:
            self.skipTest("Reference implementation OOM")
        if dropout_p > 0.0 and seq_len_q > 1024:
            self.skipTest("Will call _fill_mem_eff_dropout_mask with too many threads!")
        if TEST_WITH_ROCM and seq_len_q * seq_len_k * head_dim * batch_size > 1024 * 1024 * 128:
            torch.accelerator.empty_cache()  # Prevent memory fragmentation
        seed = 42
        scale = scale if scale is None else (1 / head_dim)
        n_heads = 4
        query = torch.rand(batch_size, n_heads, seq_len_q, head_dim,
                           device=device, dtype=dtype, requires_grad=True)
        key = torch.rand(batch_size, n_heads, seq_len_k, head_dim, device=device,
                         dtype=dtype, requires_grad=True)
        value = torch.rand(batch_size, n_heads, seq_len_k, head_dim,
                           device=device, dtype=dtype, requires_grad=True)

        higher_precision_dtype = torch.float64
        query_ref, key_ref, value_ref = query_key_value_clones(query, key, value, dtype=higher_precision_dtype)

        # Create real output
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            # Set the seed and run the kernel
            torch.manual_seed(seed)
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale)

        if dropout_p == 0.0:
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                # High Precision Math Reference
                with tf32_off():
                    out_ref = F.scaled_dot_product_attention(
                        query_ref, key_ref, value_ref,
                        dropout_p=dropout_p, is_causal=is_causal, scale=scale)
                # Low Precision Math Reference
                out_lp_ref = F.scaled_dot_product_attention(query, key, value,
                                                            dropout_p=dropout_p, is_causal=is_causal, scale=scale)
        else:
            # Create the dropout_mask
            torch.manual_seed(seed)
            dropout_mask = _get_mem_eff_drop_mask(batch_size, n_heads, seq_len_q, seq_len_k, dropout_p, seed, 0, device,
                                                  head_dim, dtype)
            # High Precision Math Reference
            with tf32_off():
                out_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    query_ref, key_ref, value_ref, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                    dropout_mask=dropout_mask)[0]
            # Low Precision Math Reference
            out_lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                dropout_mask=dropout_mask)[0]

        upstream_grad = torch.rand_like(out, requires_grad=False)

        grads = torch.autograd.grad(out, (query, key, value), upstream_grad)
        grads_ref_lp = torch.autograd.grad(out_lp_ref, (query, key, value), upstream_grad)
        with tf32_off():
            grads_ref = torch.autograd.grad(out_ref, (query_ref, key_ref, value_ref), upstream_grad)

        fudge_factors = {
            'out': 3.0 ,
            'grad_query': 150.0 ,
            'grad_key': 25.0,
            'grad_value': 8.5,
        }
        if TEST_WITH_ROCM:
            fudge_factors['out'] = 5.0
            fudge_factors['grad_key'] = 45.0
            fudge_factors['grad_query'] = 360.0
            if seq_len_k >= 1024:
                fudge_factors['grad_key'] = 70.0
            if seq_len_k >= 2048:
                fudge_factors['grad_key'] = 160.0
                fudge_factors['grad_query'] = 670.0
            if dtype == torch.float32:
                fudge_factors['grad_key'] = 90.0
            if isRocmArchAnyOf(MI350_ARCH + NAVI4_ARCH):
                fudge_factors['grad_value'] = 16.0

        check_out_and_grad(
            (out_ref, out_lp_ref, out),
            *zip(grads_ref, grads_ref_lp, grads),
            fudge_factors=fudge_factors,
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support SDPA")
    @unittest.skipIf(IS_JETSON, "causing sigkill on Jetson")
    @parametrize("batch_size", [1, 8])
    @parametrize(
        "seq_len_q",
        [8, 312, 1024, 2048] if MEM_EFF_CAPABILITY_MATCHES_SM80 else [8, 152, 512],
    )
    @parametrize(
        "seq_len_k",
        [8, 408, 1024, 2048] if MEM_EFF_CAPABILITY_MATCHES_SM80 else [8, 37, 512],
    )
    @parametrize(
        "head_dim",
        [8, 16, 96, 128] if MEM_EFF_CAPABILITY_MATCHES_SM80 and not isSM120Device else [8, 16, 32, 64],
    )
    @parametrize("is_causal", [False])
    @parametrize("dropout_p", [0.0, 0.22])
    @parametrize(
        "dtype",
        (
            [torch.float16, torch.bfloat16, torch.float32]
            if MEM_EFF_CAPABILITY_MATCHES_SM80
            else [torch.float16, torch.float32]
        ),
    )
    @parametrize("scale", [None, "l1"])
    @tf32_enabled()
    @decorateIf(
        unittest.skip('Reference implementation OOM'),
        lambda p: max(p['seq_len_q'], p['seq_len_k']) >= 2048 and _device_memory_capacity(p['device']) < 40 * 2 ** 30,
    )
    def test_mem_efficient_attention_attn_mask_vs_math_ref_grads(self, device, batch_size: int, seq_len_q: int,
                                                                 seq_len_k: int, head_dim: int, is_causal: bool,
                                                                 dropout_p: float, dtype: torch.dtype,
                                                                 scale: str):

        if max(seq_len_q, seq_len_k) >= 2048 and torch.accelerator.get_memory_info()[1] < 40 * 2**30:
            self.skipTest("Reference implementation OOM")
        if dropout_p > 0.0 and seq_len_q > 1024:
            self.skipTest("Will call _fill_mem_eff_dropout_mask with too many threads!")
        if TEST_WITH_ROCM and seq_len_q * seq_len_k * head_dim * batch_size > 1024 * 1024 * 128:
            torch.accelerator.empty_cache()  # Prevent memory fragmentation
        seed = 42
        scale = scale if scale is None else (1 / head_dim)
        n_heads = 4
        query = torch.rand(batch_size, n_heads, seq_len_q, head_dim,
                           device=device, dtype=dtype, requires_grad=True)
        key = torch.rand(batch_size, n_heads, seq_len_k, head_dim, device=device,
                         dtype=dtype, requires_grad=True)
        value = torch.rand(batch_size, n_heads, seq_len_k, head_dim,
                           device=device, dtype=dtype, requires_grad=True)

        attn_mask = torch.rand(seq_len_q, seq_len_k, device=device, dtype=dtype, requires_grad=True)

        higher_precision_dtype = torch.float64 if dtype == torch.float32 else torch.float32
        query_ref, key_ref, value_ref = query_key_value_clones(query, key, value, dtype=higher_precision_dtype)
        attn_mask_ref = attn_mask.detach().to(higher_precision_dtype).requires_grad_(True)

        # Create real output
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            # Set the seed and run the kernel
            torch.manual_seed(seed)
            out = F.scaled_dot_product_attention(query, key, value, attn_mask, dropout_p=dropout_p,
                                                 is_causal=is_causal, scale=scale)

        if dropout_p == 0.0:
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                # High Precision Math Reference
                with tf32_off():
                    out_ref = F.scaled_dot_product_attention(
                        query_ref, key_ref, value_ref, attn_mask_ref,
                        dropout_p=dropout_p, is_causal=is_causal, scale=scale)
                # Low Precision Math Reference
                out_lp_ref = F.scaled_dot_product_attention(query, key, value, attn_mask,
                                                            dropout_p=dropout_p, is_causal=is_causal, scale=scale)
        else:
            # Create the dropout_mask
            torch.manual_seed(seed)
            dropout_mask = _get_mem_eff_drop_mask(batch_size, n_heads, seq_len_q, seq_len_k, dropout_p, seed, 0, device,
                                                  head_dim, dtype)
            # High Precision Math Reference
            with tf32_off():
                out_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    query_ref, key_ref, value_ref, attn_mask_ref, dropout_p=dropout_p, is_causal=is_causal,
                    scale=scale, dropout_mask=dropout_mask)[0]
            # Low Precision Math Reference
            out_lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                query, key, value, attn_mask,
                dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                dropout_mask=dropout_mask)[0]

        upstream_grad = torch.rand_like(out, requires_grad=False)

        grads = torch.autograd.grad(out, (query, key, value, attn_mask), upstream_grad)
        grads_ref_lp = torch.autograd.grad(out_lp_ref, (query, key, value, attn_mask), upstream_grad)
        with tf32_off():
            grads_ref = torch.autograd.grad(out_ref, (query_ref, key_ref, value_ref, attn_mask_ref), upstream_grad)

        fudge_factors = {
            "out": 4,
            "grad_query": 160.0,
            "grad_key": 25.0,
            "grad_value": 8.0,
            "grad_attn_mask": 45.0,
        }
        if TEST_WITH_ROCM:
            fudge_factors['out'] = 6.0
            fudge_factors['grad_key'] = 45.0
            fudge_factors['grad_query'] = 360.0
            if seq_len_k >= 1024:
                fudge_factors['grad_key'] = 70.0
            if seq_len_k >= 2048:
                fudge_factors['grad_key'] = 160.0
                fudge_factors['grad_query'] = 670.0  # gfx90a
            if dtype == torch.float32:
                fudge_factors['grad_key'] = 90.0
                if isRocmArchAnyOf(MI350_ARCH + NAVI4_ARCH):
                    fudge_factors['grad_value'] = 16.0

        check_out_and_grad(
            (out_ref, out_lp_ref, out),
            *zip(grads_ref, grads_ref_lp, grads),
            fudge_factors=fudge_factors,
        )

    @onlyCUDA
    @unittest.skipIf(not TEST_WITH_ROCM, "ROCm CK SDPA regression")
    @unittest.skipIf(not PLATFORM_SUPPORTS_CK_SDPA, "CK SDPA is not available")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("head_dim", [32, 64, 80, 96, 128, 160, 192, 256])
    @parametrize("is_causal", [False, True])
    def test_flash_attention_ck_head_dims_gradients(
        self, device, dtype: torch.dtype, head_dim: int, is_causal: bool
    ):
        previous_library = torch.backends.cuda.preferred_rocm_fa_library()
        try:
            torch.backends.cuda.preferred_rocm_fa_library("ck")
            self.assertEqual(
                torch.backends.cuda.preferred_rocm_fa_library(),
                torch._C._ROCmFABackend.Ck,
            )
            seqlen_q, seqlen_k = 129, 129 if is_causal else 145
            shapes = (
                (2, 2, seqlen_q, head_dim),
                (2, 2, seqlen_k, head_dim),
                (2, 2, seqlen_k, head_dim),
            )
            q, k, v = (
                torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
                for shape in shapes
            )
            refs = query_key_value_clones(q, k, v, dtype=torch.float32)
            grad_out = torch.randn_like(q)
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                grads = torch.autograd.grad(out, (q, k, v), grad_out)
            with sdpa_kernel(backends=[SDPBackend.MATH]), tf32_off():
                ref_out = F.scaled_dot_product_attention(*refs, is_causal=is_causal)
                ref_grads = torch.autograd.grad(ref_out, refs, grad_out.float())
            # The flash backward computes rowsum(dO * O) from the bf16 forward output, so dq/dk
            # near the start of a causal mask carry O's rounding error where fp32 cancels to 0.
            atol, rtol = (8e-2, 1.6e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
            for name, actual, expected in zip(
                ("out", "dq", "dk", "dv"), (out, *grads), (ref_out, *ref_grads)
            ):
                with self.subTest(tensor=name):
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertTrue(torch.isfinite(expected).all())
                    self.assertEqual(actual.float(), expected, atol=atol, rtol=rtol)
        finally:
            torch.backends.cuda.preferred_rocm_fa_library(previous_library)

    @onlyCUDA
    @unittest.skipIf(not TEST_WITH_ROCM, "ROCm CK SDPA regression")
    @unittest.skipIf(not PLATFORM_SUPPORTS_CK_SDPA, "CK SDPA is not available")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("is_causal", [False, True])
    def test_flash_attention_ck_backwards_determinism(self, device, dtype: torch.dtype, is_causal: bool):
        previous_library = torch.backends.cuda.preferred_rocm_fa_library()
        try:
            torch.backends.cuda.preferred_rocm_fa_library("ck")
            # Long enough for the non-deterministic backward to split dq accumulation across workgroups.
            shape = (1, 1, 4096, 64)
            q, k, v = (torch.randn(shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
            grad_out = torch.randn(shape, device=device, dtype=dtype)
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]), use_deterministic_algorithims(True, warn_only=False):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                grads = torch.autograd.grad(out, (q, k, v), grad_out)
                for _ in range(20):
                    rerun = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                    self.assertEqual(torch.autograd.grad(rerun, (q, k, v), grad_out), grads, atol=0, rtol=0)
            refs = query_key_value_clones(q, k, v, dtype=torch.float32)
            with sdpa_kernel(backends=[SDPBackend.MATH]), tf32_off():
                out_ref = F.scaled_dot_product_attention(*refs, is_causal=is_causal)
                grads_ref = torch.autograd.grad(out_ref, refs, grad_out.float())
                out_lp_ref = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                grads_lp_ref = torch.autograd.grad(out_lp_ref, (q, k, v), grad_out)
            fudge_factors = {"out": 10.0, "grad_query": 32.0, "grad_key": 16.0}
            check_out_and_grad((out_ref, out_lp_ref, out), *zip(grads_ref, grads_lp_ref, grads), fudge_factors=fudge_factors)
        finally:
            torch.backends.cuda.preferred_rocm_fa_library(previous_library)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("n_heads", [[8, 2], [16, 8]])
    @parametrize("seqlen_k", [4, 256, 1024])
    def test_flash_attention_ck_gqa_seqlen_q_1(self, device, dtype: torch.dtype,
                                               n_heads: list[int], seqlen_k: int):
        # Regression: the CK flash-attention host wrapper mis-ported the
        # seqlenq_ngroups_swapped optimization, which triggers for GQA
        # (num_heads_q > num_heads_kv) with seqlen_q == 1 (single-query decode).
        # It fed the un-swapped q / original-shaped output to the kernel, so the
        # kernel strided out of bounds and returned finite garbage (up to ~FLT_MAX)
        # that overflowed to NaN/Inf downstream. Verify the CK output is finite and
        # matches the math reference for this previously-untested shape.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if (
            torch.backends.cuda.preferred_rocm_fa_library()
            != torch._C._ROCmFABackend.Ck
        ):
            self.skipTest("CK SDPA backend not available")
        batch_size, head_dim, seqlen_q = 8, 128, 1
        num_heads_q, num_heads_kv = n_heads
        q = torch.rand(
            batch_size, num_heads_q, seqlen_q, head_dim,
            device=device, dtype=dtype,
        )
        k = torch.rand(
            batch_size, num_heads_kv, seqlen_k, head_dim,
            device=device, dtype=dtype,
        )
        v = torch.rand(
            batch_size, num_heads_kv, seqlen_k, head_dim,
            device=device, dtype=dtype,
        )
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=False, enable_gqa=True
            )
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            ref = F.scaled_dot_product_attention(
                q.double(), k.double(), v.double(),
                dropout_p=0.0, is_causal=False, enable_gqa=True,
            )
        msg = (
            f"dtype={dtype}, num_heads_q={num_heads_q}, "
            f"num_heads_kv={num_heads_kv}, seqlen_k={seqlen_k}"
        )
        self.assertFalse(
            torch.isnan(out).any().item(),
            lambda _m: f"{_m}\nCK GQA seqlen_q==1 produced NaN ({msg})",
        )
        self.assertFalse(
            torch.isinf(out).any().item(),
            lambda _m: f"{_m}\nCK GQA seqlen_q==1 produced Inf ({msg})",
        )
        self.assertEqual(out, ref.to(out.dtype), atol=2e-2, rtol=2e-2)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "Does not support SDPA or pre-SM80 hardware",
    )
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("head_dim", [64, 96, 128])
    @parametrize("n_heads", [[8, 8], [8, 2]])
    @parametrize("seqlen_k", [64, 1000])
    def test_flash_attention_ck_backward_seqlen_q_1(self, device, dtype: torch.dtype, head_dim: int,
                                                    n_heads: list[int], seqlen_k: int):
        # On gfx950 the aiter asm backward kernel for head dims 65..128 returned
        # wrong dq/dk/dv (or NaN, or faulted) when seqlen_q == 1.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if torch.backends.cuda.preferred_rocm_fa_library() != torch._C._ROCmFABackend.Ck:
            self.skipTest("CK SDPA backend not available")
        num_heads_q, num_heads_kv = n_heads
        q = torch.randn(2, num_heads_q, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(2, num_heads_kv, seqlen_k, head_dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(2, num_heads_kv, seqlen_k, head_dim, device=device, dtype=dtype, requires_grad=True)
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        grad_out = torch.randn_like(out)
        grads = torch.autograd.grad(out, (q, k, v), grad_out)

        q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, enable_gqa=True)
        grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad_out.float())

        tol = 2e-2 if dtype == torch.float16 else 6e-2
        for name, actual, expected in zip(("out", "dq", "dk", "dv"), (out, *grads), (out_ref, *grads_ref)):
            self.assertEqual(actual.float(), expected, atol=tol * expected.abs().max().item(), rtol=0, msg=name)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    def test_flash_attention_ck_unaligned_sequence_padding(self, device):
        # This and the three CK tests below run wherever CK SDPA is built -- the
        # gate is is_ck_sdpa_available(), not an arch list -- and none of them
        # branch on gfx950. What they prove does vary by arch: the generator
        # emits the qr_async_trload instances this change re-guards only in the
        # gfx950 bucket (gfx950 gets 192 of them, gfx9 none), so the emitted gfx9
        # dispatch chain is byte-identical before and after. On gfx942 these are
        # no-regression coverage; on gfx950 they also cover the re-routed arms.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if (
            torch.backends.cuda.preferred_rocm_fa_library()
            != torch._C._ROCmFABackend.Ck
        ):
            self.skipTest("CK SDPA backend not available")

        cases = (
            ("cmf_self_d128", torch.float16, 128, 1, 24, 24, 128),
            ("gfx950_fault", torch.bfloat16, 5, 2, 4, 656, 128),
            ("oba_self_d192", torch.float16, 128, 1, 200, 200, 192),
            ("cmf_self_d256", torch.float16, 128, 1, 24, 24, 256),
            ("cmf_cross_aligned", torch.float16, 1, 1, 16, 96, 128),
        )
        for name, dtype, batch, heads, seqlen_q, seqlen_k, head_dim in cases:
            with self.subTest(name=name):
                q = torch.rand(
                    batch, heads, seqlen_q, head_dim, device=device, dtype=dtype
                )
                k = torch.rand(
                    batch, heads, seqlen_k, head_dim, device=device, dtype=dtype
                )
                v = torch.rand(
                    batch, heads, seqlen_k, head_dim, device=device, dtype=dtype
                )
                with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                    out = F.scaled_dot_product_attention(q, k, v)
                with sdpa_kernel(backends=[SDPBackend.MATH]):
                    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
                self.assertFalse(torch.isnan(out).any().item(), name)
                self.assertFalse(torch.isinf(out).any().item(), name)
                self.assertEqual(out, ref.to(out.dtype), atol=2e-2, rtol=2e-2)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Does not support Efficient Attention",
    )
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    def test_mem_eff_attention_ck_unaligned_dense_bias(self, device):
        # Numerical/path coverage for the one entry point that hands CK a dense
        # additive bias. FLASH_ATTENTION rejects attn_mask outright and the flash
        # wrapper passes mha_fwd_ck a null bias (attention.cu:136), so the
        # bias-carrying instances are reachable only through
        # _efficient_attention_forward (attention.cu:1661 -> mem_eff_forward_ck).
        # Not a fail-before repro on any arch; see the note above about what the
        # gfx9 and gfx950 dispatch chains actually differ in.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if (
            torch.backends.cuda.preferred_rocm_fa_library()
            != torch._C._ROCmFABackend.Ck
        ):
            self.skipTest("CK SDPA backend not available")

        # CK wants the bias dtype to match q/k/v (sdp_utils.cpp:1230-1236) and
        # ROCm mem-eff declines GQA/MQA, so the head counts stay equal.
        cases = (
            ("bias_d128_cmf_self", torch.float16, 4, 2, 24, 24, 128),
            ("bias_d128_tail", torch.bfloat16, 2, 4, 4, 656, 128),
            ("bias_d64_tail", torch.float16, 2, 4, 17, 129, 64),
        )
        for name, dtype, batch, heads, seqlen_q, seqlen_k, head_dim in cases:
            with self.subTest(name=name):
                q = torch.rand(
                    batch, heads, seqlen_q, head_dim, device=device, dtype=dtype
                )
                k = torch.rand(
                    batch, heads, seqlen_k, head_dim, device=device, dtype=dtype
                )
                v = torch.rand(
                    batch, heads, seqlen_k, head_dim, device=device, dtype=dtype
                )
                bias = torch.randn(
                    batch, heads, seqlen_q, seqlen_k, device=device, dtype=dtype
                )
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                with sdpa_kernel(backends=[SDPBackend.MATH]):
                    with tf32_off():
                        golden = F.scaled_dot_product_attention(
                            q.float(), k.float(), v.float(), attn_mask=bias.float()
                        )
                    lp_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                self.assertFalse(torch.isnan(out).any().item(), name)
                self.assertFalse(torch.isinf(out).any().item(), name)
                _check_equal(golden, lp_ref, out, 4.0, f"out[{name}]")

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
        "Does not support Efficient Attention",
    )
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_mem_eff_attention_ck_dropout_fwd_bwd_same_mask(self, device, dtype: torch.dtype):
        # The backward must replay the dropout mask of the forward, using the
        # seed/offset the forward returns. With seq_len == head_dim, v = I gives
        # out = dropout(P) and grad_out = I gives grad_v = dropout(P)^T, so the
        # zeros of both are the elements each pass dropped.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if torch.backends.cuda.preferred_rocm_fa_library() != torch._C._ROCmFABackend.Ck:
            self.skipTest("CK SDPA backend not available")
        batch, heads, n = 2, 4, 64
        q = torch.randn(batch, heads, n, n, device=device, dtype=dtype)
        k = torch.randn(batch, heads, n, n, device=device, dtype=dtype)
        eye = torch.eye(n, device=device, dtype=dtype).expand(batch, heads, n, n)
        v = eye.clone().requires_grad_()
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
        (grad_v,) = torch.autograd.grad(out, v, eye)
        kept = out != 0
        self.assertTrue(0.4 < kept.float().mean().item() < 0.6)
        self.assertEqual(kept, grad_v.transpose(-2, -1) != 0)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    def test_flash_attention_ck_unaligned_dropout(self, device):
        # Dropout selects a different set of CK instances (randval is its own
        # trait) and writes one mask element per (row, column), so comparing
        # against a plain math reference would only show that `out` is finite.
        # Reuse the debug-mask replay test_flash_attention_vs_math_ref_grads
        # uses, so the reference applies exactly the mask CK applied and the
        # comparison is sensitive to the tile tails these shapes land on.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if (
            torch.backends.cuda.preferred_rocm_fa_library()
            != torch._C._ROCmFABackend.Ck
        ):
            self.skipTest("CK SDPA backend not available")

        # Every head_dim here is already a multiple of 8, so unlike
        # test_flash_attention_vs_math_ref_grads there is no pad_last_dim round trip.
        cases = (
            ("dropout_d128_cmf_self", torch.float16, 4, 2, 24, 24, 128, 0.25),
            ("dropout_d128_tail", torch.bfloat16, 2, 4, 4, 656, 128, 0.5),
            ("dropout_d64_tail", torch.float16, 2, 4, 17, 129, 64, 0.33),
        )
        for name, dtype, batch, heads, sq, sk, head_dim, dropout_p in cases:
            with self.subTest(name=name):
                q = torch.rand(batch, heads, sq, head_dim, device=device, dtype=dtype)
                k = torch.rand(batch, heads, sk, head_dim, device=device, dtype=dtype)
                v = torch.rand(batch, heads, sk, head_dim, device=device, dtype=dtype)

                output_tuple = torch.ops.aten._scaled_dot_product_flash_attention(
                    q, k, v, dropout_p=dropout_p, is_causal=False, return_debug_mask=True
                )
                out = output_tuple[0]
                softmax_mask = self.convert_flash_attn_S_to_softmax(
                    output_tuple[-1],
                    sq,
                    sk,
                    torch.ones(batch, sq, device=device, dtype=torch.bool),
                    torch.ones(batch, sk, device=device, dtype=torch.bool),
                    causal=False,
                )[:, :, :sq, :sk]
                # CK cannot be handed a dropout mask, so recover the one it used
                # from the randval it reported -- same threshold as the sweep above.
                dropout_mask = _ck_dropout_keep_mask(softmax_mask, dropout_p).to(torch.float32)
                self.assertEqual(
                    tuple(dropout_mask.shape), (batch, heads, sq, sk), name
                )

                with tf32_off():
                    golden = torch.ops.aten._scaled_dot_product_attention_math(
                        q.float(), k.float(), v.float(), dropout_p=dropout_p,
                        is_causal=False, dropout_mask=dropout_mask,
                    )[0]
                lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    q, k, v, dropout_p=dropout_p,
                    is_causal=False, dropout_mask=dropout_mask,
                )[0]
                self.assertFalse(torch.isnan(out).any().item(), name)
                self.assertFalse(torch.isinf(out).any().item(), name)
                _check_equal(golden, lp_ref, out, 4.0, f"out[{name}]")

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CK_SDPA,
        "Regression is specific to the ROCm CK SDPA backend",
    )
    @setSdpaBackendsToDefaultFinally
    @decorateIf(
        unittest.skip('Reference for the exact D108947199 shape needs ~1GB'),
        lambda p: torch.device(p['device']).type == 'cuda' and torch.cuda.get_device_properties(p['device']).total_memory < 16 * 2 ** 30,
    )
    def test_flash_attention_ck_gqa_seqlen_q_1_large_ngroups(self, device):
        # The shape from D108947199: 4000 query heads over 2 kv heads at
        # seqlen_q == 1, which mha_fwd_ck.hip:314 rewrites into a seqlen_q == 2000
        # launch (ngroups becomes the query length). test_flash_attention_ck_gqa_
        # seqlen_q_1 above only reaches ngroups 4 and 2, so nothing else covers a
        # post-swap query length in the thousands. D108947199 itself is a separate
        # accepted-but-unlanded follow-up; this pins the numerics of the swapped
        # launch, it is not a fail-before repro for that diff.
        torch.backends.cuda.preferred_rocm_fa_library("ck")
        if (
            torch.backends.cuda.preferred_rocm_fa_library()
            != torch._C._ROCmFABackend.Ck
        ):
            self.skipTest("CK SDPA backend not available")

        batch, num_heads_q, num_heads_kv = 32, 4000, 2
        seqlen_q, seqlen_k, head_dim = 1, 656, 128
        ngroups = num_heads_q // num_heads_kv
        dtype = torch.float16
        # The fp32 reference materializes a [32, 2, 2000, 656] score matrix.
        if torch.cuda.get_device_properties(device).total_memory < 16 * 2**30:
            self.skipTest("Reference for the exact D108947199 shape needs ~1GB")
        torch.cuda.empty_cache()

        q = torch.rand(
            batch, num_heads_q, seqlen_q, head_dim, device=device, dtype=dtype
        )
        k = torch.rand(
            batch, num_heads_kv, seqlen_k, head_dim, device=device, dtype=dtype
        )
        v = torch.rand(
            batch, num_heads_kv, seqlen_k, head_dim, device=device, dtype=dtype
        )
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        # Reference through the same rewrite the wrapper performs. GQA maps query
        # head h onto kv head h // ngroups, so folding the groups into the query
        # length is exact -- and it avoids expanding kv to 4000 heads, which at
        # this shape would be several terabytes.
        q_swapped = q.reshape(batch, num_heads_kv, ngroups * seqlen_q, head_dim)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            with tf32_off():
                golden = F.scaled_dot_product_attention(
                    q_swapped.float(), k.float(), v.float()
                ).reshape(batch, num_heads_q, seqlen_q, head_dim)
            lp_ref = F.scaled_dot_product_attention(q_swapped, k, v).reshape(
                batch, num_heads_q, seqlen_q, head_dim
            )

        self.assertEqual(out.shape, q.shape)
        self.assertFalse(torch.isnan(out).any().item())
        self.assertFalse(torch.isinf(out).any().item())
        _check_equal(golden, lp_ref, out, 4.0, "out")

    @onlyCUDA
    @parametrize("gold_dtype", [torch.float32, torch.float64])
    @parametrize("masked", [False, True])
    def test_check_out_and_grad_batched_dispatch(self, device, gold_dtype, masked):
        golden = torch.ones((2, 3), device=device, dtype=gold_dtype)
        values = [(golden, golden.to(torch.bfloat16), golden.to(torch.float16)) for _ in range(5)]
        arguments = (*values[:4], values[4] if masked else None)
        with patch(f"{__name__}._check_out_and_grad_legacy", wraps=_check_out_and_grad_legacy) as legacy, \
                patch(f"{__name__}._check_equal", wraps=_check_equal) as scalar:
            check_out_and_grad(*arguments)
            check_out_and_grad(*arguments, fudge_factors={})
            legacy.assert_not_called()
            scalar.assert_not_called()
        values[2][2].zero_()
        values[4][2].zero_()
        with self.assertRaisesRegex(ValueError, "^grad_key Test error"):
            check_out_and_grad(*arguments)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "Does not support SDPA or pre-SM80 hardware",
    )
    @unittest.skipIf(IS_JETSON, "causing sigkill on Jetson")
    @setSdpaBackendsToDefaultFinally
    @parametrize("batch_size", [1, 8])
    @parametrize("seq_len_q", [4, 143, 2048])
    @parametrize("seq_len_k", [4, 127, 579, 2048])
    @parametrize("head_dim", [8, 203, 256])
    @parametrize("is_causal", [True, False])
    @parametrize("dropout_p", [0.0, 0.22, 0.48])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("scale", [None, "l1"])
    @parametrize("enable_gqa,n_heads", [(True, [16, 8]), (True, [10, 2]), (False, [4, 4])])
    @parametrize("sdpa_backend", ["aotriton", "ck"] if PLATFORM_SUPPORTS_CK_SDPA else ["aotriton"])
    @tf32_enabled()
    @decorateIf(
        unittest.skip('Flash attention on SM86-SM89 and SM120-SM121 for head_dim > 192 is currently disabled'),
        lambda p: not TEST_WITH_ROCM and (isSM8XDevice or isSM120Device) and (p['head_dim'] in range(193, 256 + 1)),
    )
    @decorateIf(
        unittest.skip('Flash V2 does not accept is_casual when seq_len_q != seq_len_k'),
        lambda p: p['is_causal'] and p['seq_len_q'] != p['seq_len_k'],
    )
    @decorateIf(
        unittest.skip('Reference implementation OOM'),
        lambda p: max(p['seq_len_q'], p['seq_len_k']) >= 2048 and _device_memory_capacity(p['device']) < 40 * 2 ** 30,
    )
    @decorateIf(
        unittest.skip('CK does not support head dims over 128'),
        lambda p: TEST_WITH_ROCM and p['sdpa_backend'] == 'ck' and (p['head_dim'] > 128),
    )
    def test_flash_attention_vs_math_ref_grads(self, device, batch_size: int, seq_len_q: int, seq_len_k: int,
                                               head_dim: int, is_causal: bool, dropout_p: float,
                                               dtype: torch.dtype, scale: str, enable_gqa: bool,
                                               n_heads: list[int], sdpa_backend: str):
        if (
            not TEST_WITH_ROCM
            and (isSM8XDevice or isSM120Device)
            and head_dim in range(193, 256 + 1)
        ):
            self.skipTest("Flash attention on SM86-SM89 and SM120-SM121 for head_dim > 192 is currently disabled")
        if is_causal and seq_len_q != seq_len_k:
            self.skipTest("Flash V2 does not accept is_casual when seq_len_q != seq_len_k")
        if (TEST_WITH_ROCM or TEST_XPU) and seq_len_q >= 1024 and seq_len_k >= 1024 and batch_size > 1:
            torch.accelerator.empty_cache()  # Prevent memory fragmentation
        if max(seq_len_q, seq_len_k) >= 2048 and torch.accelerator.get_memory_info()[1] < 40 * 2**30:
            self.skipTest("Reference implementation OOM")

        # ROCm now supports 2 different backends for SDPA that require different set up.
        TEST_WITH_CK = False
        if TEST_WITH_ROCM:
            torch.backends.cuda.preferred_rocm_fa_library(sdpa_backend)
            # When no args are given to preferred_rocm_fa_library, it acts as a getter
            TEST_WITH_CK = (torch.backends.cuda.preferred_rocm_fa_library() == torch._C._ROCmFABackend.Ck)

        if TEST_WITH_CK and head_dim > 128:
            self.skipTest("CK does not support head dims over 128")

        scale = scale if scale is None else (1 / head_dim)
        num_heads_q, num_heads_kv = n_heads

        query = torch.rand(batch_size, num_heads_q, seq_len_q, head_dim,
                           device=device, dtype=dtype, requires_grad=True)
        key = torch.rand(batch_size, num_heads_kv, seq_len_k, head_dim, device=device,
                         dtype=dtype, requires_grad=True)
        value = torch.rand(batch_size, num_heads_kv, seq_len_k, head_dim,
                           device=device, dtype=dtype, requires_grad=True)

        higher_precision_dtype = torch.float64 if dtype == torch.float32 else torch.float32
        query_ref, key_ref, value_ref = query_key_value_clones(query, key, value, dtype=higher_precision_dtype)

        is_dropout = dropout_p > 0.0

        if not is_dropout:
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                out = F.scaled_dot_product_attention(
                    query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                # High Precision Math Reference
                with tf32_off():
                    out_ref = F.scaled_dot_product_attention(
                        query_ref, key_ref, value_ref, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
                # Low Precision Math Reference
                out_lp_ref = F.scaled_dot_product_attention(
                    query, key, value, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        else:
            # Problem: We pad sizes in the composite region of the top level SDPA. But we need the
            # Debug mask when have dropout. So I am going to manually pad up here when testing dropout
            q_padded, q_og_size = pad_last_dim(query, 8)
            k_padded, k_og_size = pad_last_dim(key, 8)
            v_padded, v_og_size = pad_last_dim(value, 8)
            # scale needs to be calculated on the og head_size
            if scale is None:
                scale = 1 / math.sqrt(q_og_size)
            output_tuple = torch.ops.aten._scaled_dot_product_flash_attention(
                q_padded, k_padded, v_padded, dropout_p=dropout_p, is_causal=is_causal, scale=scale, return_debug_mask=is_dropout)
            out = output_tuple[0]
            out = out[..., :v_og_size]
            # Build dropout_mask
            dbug_mask = output_tuple[-1]
            softmax_mask = self.convert_flash_attn_S_to_softmax(
                dbug_mask, seq_len_q, seq_len_k, None, None,
                causal=is_causal)[:, :, :seq_len_q, :seq_len_k]

            # This is the default implementation for the mask but we need to match CK if we are using it
            dropout_mask = softmax_mask >= 0

            # This logic matches how CK calculates the dropout mask.
            # This is necessary because CK doesn't support passing in custom dropout masks
            # So we use this logic to ensure we are comparing apples to apples.
            if TEST_WITH_CK:
                dropout_mask = _ck_dropout_keep_mask(softmax_mask, dropout_p).to(torch.float32)

            # High Precision Math Reference
            with tf32_off():
                out_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    query_ref, key_ref, value_ref, dropout_p=dropout_p, is_causal=is_causal,
                    scale=scale, dropout_mask=dropout_mask, enable_gqa=enable_gqa)[0]
            # Low Precision Math Reference
            out_lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                query, key, value, dropout_mask=dropout_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)[0]

        upstream_grad = torch.rand_like(out, requires_grad=False)

        # Backward for Flash Attention on SM86-SM89 and SM120-SM121 with
        # head_dim >= 193 is currently disabled.
        if (
            not TEST_WITH_ROCM
            and (isSM8XDevice or isSM120Device)
            and head_dim in range(193, 256)
        ):
            self.assertRaises(RuntimeError, lambda: out.backward(upstream_grad))
            return

        grads = torch.autograd.grad(out, (query, key, value), upstream_grad)
        grads_ref_lp = torch.autograd.grad(out_lp_ref, (query, key, value), upstream_grad)
        with tf32_off():
            grads_ref = torch.autograd.grad(out_ref, (query_ref, key_ref, value_ref), upstream_grad)

        fudge_factors = {
            'out': 4,
            'grad_query': 180.0,
            'grad_key': 16,
            'grad_value': 4,
        }
        if TEST_WITH_ROCM:

            fudge_factors['grad_value'] = 6.0
            if TEST_WITH_CK:
                fudge_factors['out'] = 5.0
                fudge_factors['grad_key'] = 145.0
                fudge_factors['grad_query'] = 855.0  # ck min = 855.0
                if seq_len_k >= 1024:
                    fudge_factors['grad_key'] = 70.0
                if seq_len_k >= 2048:
                    fudge_factors['grad_key'] = 190.0
                    fudge_factors['grad_query'] = 1550.0  # NEW CK MIN
                    if seq_len_q >= 2048:
                        fudge_factors['grad_query'] = 1100.0
                if dtype == torch.float32:
                    fudge_factors['grad_key'] = 90.0
            else:
                fudge_factors['out'] = 6.0
                fudge_factors['grad_key'] = 45.0
                fudge_factors['grad_query'] = 360.0
                if seq_len_k >= 1024:
                    fudge_factors['grad_key'] = 70.0
                if seq_len_k >= 2048:
                    fudge_factors['grad_key'] = 190.0
                    fudge_factors['grad_query'] = 650.0
                    if seq_len_q >= 2048:
                        fudge_factors['grad_query'] = 1100.0
                if dtype == torch.float32:
                    fudge_factors['grad_key'] = 90.0

        check_out_and_grad(
            (out_ref, out_lp_ref, out),
            *zip(grads_ref, grads_ref_lp, grads),
            fudge_factors=fudge_factors,
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "Does not support SDPA or pre-SM80 hardware",
    )
    @parametrize("batch_size", [1, 8])
    @parametrize("seq_len_q", [256, 1024])
    @parametrize("seq_len_k", [256, 1024])
    @parametrize("head_dim", [32, 64])
    @parametrize("is_causal", [True, False])
    @parametrize("dropout_p", [0.0, 0.22])
    @parametrize("dtype", [torch.float16])
    @parametrize("fused_kernel", PLATFORM_SPECIFIC_SDPA)
    @tf32_enabled()
    @decorateIf(
        unittest.skip('Flash V2 does not accept is_casual when seq_len_q != seq_len_k'),
        lambda p: p['fused_kernel'] == SDPBackend.FLASH_ATTENTION and p['is_causal'] and (p['seq_len_q'] != p['seq_len_k']),
    )
    def test_fused_attention_vs_math_ref_grads_cudagraph(self, device, batch_size: int,
                                                         seq_len_q: int, seq_len_k: int,
                                                         head_dim: int,
                                                         is_causal: bool,
                                                         dropout_p: float,
                                                         dtype: torch.dtype,
                                                         fused_kernel: SDPBackend):
        def get_dropout_mask(output, fused_kernel, batch_size, n_heads, q_len, kv_len, dropout_p, device=device):
            if fused_kernel == SDPBackend.EFFICIENT_ATTENTION:
                output_seed, output_offset = output_tuple[2], output_tuple[3]
                output_seed = output_seed.item()
                output_offset = output_offset.item()
                return _get_mem_eff_drop_mask(batch_size, n_heads, q_len, kv_len, dropout_p, output_seed, output_offset,
                                              device, head_dim, dtype)
            else:
                # Build dropout_mask
                dbug_mask = output_tuple[-1]
                query_padding_mask = torch.ones(
                    batch_size, seq_len_q, device=device, dtype=torch.bool)
                key_padding_mask = torch.ones(
                    batch_size, seq_len_k, device=device, dtype=torch.bool)

                softmax_mask = self.convert_flash_attn_S_to_softmax(
                    dbug_mask, seq_len_q, seq_len_k, query_padding_mask, key_padding_mask,
                    causal=is_causal)[:, :, :seq_len_q, :seq_len_k]
                dropout_mask = softmax_mask >= 0
                # CK returns its random bytes, not a signed softmax; match CK's keep rule as the dense test does.
                if _is_rocm_ck_fa():
                    dropout_mask = _ck_dropout_keep_mask(softmax_mask, dropout_p)
                return dropout_mask

        if fused_kernel == SDPBackend.FLASH_ATTENTION and is_causal and seq_len_q != seq_len_k:
            self.skipTest("Flash V2 does not accept is_casual when seq_len_q != seq_len_k")

        seed = 42
        n_heads = 4
        query = torch.rand(batch_size, n_heads, seq_len_q, head_dim,
                           device=device, dtype=dtype, requires_grad=True)
        key = torch.rand(batch_size, n_heads, seq_len_k, head_dim, device=device,
                         dtype=dtype, requires_grad=True)
        value = torch.rand(batch_size, n_heads, seq_len_k, head_dim,
                           device=device, dtype=dtype, requires_grad=True)

        fused_op = (torch.ops.aten._scaled_dot_product_efficient_attention
                    if fused_kernel == SDPBackend.EFFICIENT_ATTENTION else torch.ops.aten._scaled_dot_product_flash_attention
                    if fused_kernel == SDPBackend.FLASH_ATTENTION else torch.ops.aten._scaled_dot_product_cudnn_attention)

        higher_precision_dtype = torch.float64 if dtype == torch.float32 else torch.float32
        query_ref, key_ref, value_ref = query_key_value_clones(query, key, value, dtype=higher_precision_dtype)

        # warmup
        s = torch.Stream()
        s.wait_stream(torch.accelerator.current_stream())
        # Set the global seed before capture
        torch.manual_seed(seed)
        kwargs = {"dropout_p": dropout_p, "is_causal": is_causal}
        if fused_kernel == SDPBackend.EFFICIENT_ATTENTION:
            kwargs["compute_log_sumexp"] = True
            kwargs["attn_bias"] = None
        if fused_kernel == SDPBackend.FLASH_ATTENTION:
            kwargs['return_debug_mask'] = dropout_p > 0.0
        if fused_kernel == SDPBackend.CUDNN_ATTENTION:
            kwargs["compute_log_sumexp"] = True
            kwargs["attn_bias"] = None
            if "return_debug_mask" in kwargs:
                kwargs.pop("return_debug_mask")
        with s:
            # Create real output
            output_tuple = fused_op(query, key, value, **kwargs)

        torch.accelerator.current_stream().wait_stream(s)
        out = output_tuple[0]
        upstream_grad = torch.rand_like(out, requires_grad=False)
        s.wait_stream(torch.accelerator.current_stream())
        with s:
            out.backward(upstream_grad)
        for x in (query, key, value):
            x.grad = None
        g = torch.xpu.XPUGraph() if TEST_XPU else torch.cuda.CUDAGraph()
        # Create real output
        with (torch.xpu.graph(g) if TEST_XPU else torch.cuda.graph(g)):
            torch.rand_like(query, device=query.device)  # test non-zero intragraph offset
            # Create real output
            output_tuple = fused_op(query, key, value, **kwargs)
            if not all(not isinstance(o, torch.Tensor) or o.is_cuda or o.is_xpu for o in output_tuple):
                raise AssertionError("expected all tensor outputs to be on cuda or xpu")
        g.replay()
        out_first = output_tuple[0].clone()
        g.replay()
        out = output_tuple[0]
        if dropout_p == 0.0:
            self.assertEqual(out_first, out, atol=0, rtol=0)
        else:
            # replays produce different results
            self.assertNotEqual(out_first, out)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            if dropout_p == 0.0:
                # High Precision Math Reference
                with tf32_off():
                    out_ref = F.scaled_dot_product_attention(
                        query_ref, key_ref, value_ref,
                        dropout_p=dropout_p, is_causal=is_causal)
                # Low Precision Math Reference
                out_lp_ref = F.scaled_dot_product_attention(query, key, value,
                                                            dropout_p=dropout_p, is_causal=is_causal)
            # cuDNN attention doesn't support returning dropout mask
            elif fused_kernel != SDPBackend.CUDNN_ATTENTION:
                # Create the dropout_mask
                dropout_mask = get_dropout_mask(output_tuple, fused_kernel, batch_size,
                                                n_heads, seq_len_q, seq_len_k, dropout_p, device)
                # High Precision Math Reference
                with tf32_off():
                    out_ref = torch.ops.aten._scaled_dot_product_attention_math(
                        query_ref, key_ref, value_ref, dropout_p=dropout_p, is_causal=is_causal,
                        dropout_mask=dropout_mask)[0]
                # Low Precision Math Reference
                out_lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    query, key, value, dropout_p=dropout_p, is_causal=is_causal,
                    dropout_mask=dropout_mask)[0]

        g1 = torch.xpu.XPUGraph() if TEST_XPU else torch.cuda.CUDAGraph()
        with (torch.xpu.graph(g1) if TEST_XPU else torch.cuda.graph(g1)):
            grads = torch.autograd.grad(out, (query, key, value), upstream_grad)
        g1.replay()
        if fused_kernel != SDPBackend.CUDNN_ATTENTION or dropout_p == 0.0:
            grads_ref_lp = torch.autograd.grad(out_lp_ref, (query, key, value), upstream_grad)
            with tf32_off():
                grads_ref = torch.autograd.grad(out_ref, (query_ref, key_ref, value_ref), upstream_grad)

            fudge_factors = {
                'out': 3.0,
                'grad_query': 110.0,
                'grad_key': 8.0,
                'grad_value': 3.0,
            }
            if TEST_WITH_ROCM:
                fudge_factors['out'] = 6.0
                fudge_factors['grad_value'] = 6.0
            check_out_and_grad(
                (out_ref, out_lp_ref, out),
                *zip(grads_ref, grads_ref_lp, grads),
                fudge_factors=fudge_factors
            )

    @skipIfXpu(msg="NotImplementedError 'aten::_efficient_attention_backward'")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Does not support mem efficient attention")
    def test_mem_eff_backward_outside_capture_after_graph_replay(self, device):
        # A forward captured in a CUDA graph returns its dropout seed/offset on
        # device; running backward on them outside capture used to segfault.
        q, k, v = (torch.randn(2, 4, 128, 64, device=device, dtype=torch.float16) for _ in range(3))
        fwd = torch.ops.aten._scaled_dot_product_efficient_attention
        bwd = torch.ops.aten._scaled_dot_product_efficient_attention_backward
        dropout_p = 0.1

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fwd(q, k, v, None, True, dropout_p, False)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out, lse, seed, offset = fwd(q, k, v, None, True, dropout_p, False)
        g.replay()
        self.assertTrue(seed.is_cuda and offset.is_cuda)

        grad_out = torch.ones_like(out)
        args = (grad_out, q, k, v, None, out, lse, seed, offset, dropout_p, [True, True, True, False], False)
        grads = bwd(*args)
        # Reference: the same backward captured and replayed, which has always
        # consumed device seed/offset. ROCm backends need device seed/offset,
        # so a CPU-copy reference is not portable.
        g_bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bwd):
            grads_ref = bwd(*args)
        g_bwd.replay()
        self.assertEqual(grads[:3], grads_ref[:3])

    @skipIfCppFakeTensor("no nested tensor support")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if
                 PLATFORM_SUPPORTS_FLASH_ATTENTION else [SDPBackend.EFFICIENT_ATTENTION])
    def test_fused_kernels_seq_len_1_inputs(self, device, fused_kernel):
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.float16)
        batch, num_heads, head_dim = 32, 16, 64
        seq_lens = torch.randint(low=1, high=32, size=(batch,))
        # make sure some seq_lens are 1
        num_ones = 10
        indices = torch.randint(low=0, high=batch, size=(num_ones,))
        seq_lens.scatter_(0, indices, 1)

        shape = SdpaShape(batch, num_heads, seq_lens.tolist(), head_dim)
        query = rand_nested_tensor(shape)
        key = rand_nested_tensor(shape)
        value = rand_nested_tensor(shape)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with sdpa_kernel(backends=[fused_kernel]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous().to(torch.float32),
                key.contiguous().to(torch.float32),
                value.contiguous().to(torch.float32),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(torch.float16), atol=1e-3, rtol=1e-2)

    @skipIfCppFakeTensor("no nested tensor support")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FUSED_ATTENTION, "Fused SDPA was not built for this system")
    @parametrize("kernel", [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if
                 PLATFORM_SUPPORTS_FLASH_ATTENTION else [SDPBackend.EFFICIENT_ATTENTION])
    @parametrize("expand_q_batch", [True, False])
    @parametrize("expand_k_batch", [True, False])
    @parametrize("expand_v_batch", [True, False])
    @parametrize("expand_q_num_heads", [True, False])
    @parametrize("expand_k_num_heads", [True, False])
    @parametrize("expand_v_num_heads", [True, False])
    def test_fused_kernels_nested_broadcasting(
        self,
        device,
        kernel,
        expand_q_batch,
        expand_k_batch,
        expand_v_batch,
        expand_q_num_heads,
        expand_k_num_heads,
        expand_v_num_heads,
    ):
        is_efficient = kernel == SDPBackend.EFFICIENT_ATTENTION
        dtype = torch.float32 if is_efficient else torch.float16
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=dtype)
        batch, num_heads, head_dim = 32, 8, 64
        head_dim_v = 32 if is_efficient else head_dim
        seq_lens_q = (torch.randint(low=1, high=5, size=(1,)).item()
                      if expand_q_batch
                      else torch.randint(low=1, high=32, size=(batch,)).tolist())
        seq_lens_kv = (torch.randint(low=1, high=5, size=(1,)).item()
                       if (expand_k_batch or expand_v_batch)
                       else torch.randint(low=1, high=32, size=(batch,)).tolist())

        batch_q = 1 if expand_q_batch else batch
        batch_k = 1 if expand_k_batch else batch
        batch_v = 1 if expand_v_batch else batch

        # handle case where all batch_sizes are 1
        batch = max(batch_q, batch_k, batch_v)

        num_heads_q = 1 if expand_q_num_heads else num_heads
        num_heads_k = 1 if expand_k_num_heads else num_heads
        num_heads_v = 1 if expand_v_num_heads else num_heads

        # handle case where all num_heads are 1
        num_heads = max(num_heads_q, num_heads_k, num_heads_v)

        q_shape = SdpaShape(batch_q, num_heads_q, seq_lens_q, head_dim)
        k_shape = SdpaShape(batch_k, num_heads_k, seq_lens_kv, head_dim)
        v_shape = SdpaShape(batch_v, num_heads_v, seq_lens_kv, head_dim_v)

        query = rand_nested_tensor(q_shape)
        key = rand_nested_tensor(k_shape)
        value = rand_nested_tensor(v_shape)

        def _broadcast(t, batch_broadcasted, num_heads_broadcasted):
            if batch_broadcasted and num_heads_broadcasted:
                # (1, seq_len, 1, head_dim) -> (batch, seq_len, num_heads, head_dim)
                result = torch.nested.nested_tensor(
                    [t[0].expand(-1, num_heads, t.size(-1)) for _ in range(batch)], dtype=torch.float32)
            elif batch_broadcasted:
                # (1, seq_len, num_heads, head_dim) -> (batch, seq_len, num_heads, head_dim)
                result = torch.nested.nested_tensor([t[0] for _ in range(batch)], dtype=torch.float32)
            elif num_heads_broadcasted:
                # (batch, seq_len, 1, head_dim) -> (batch, seq_len, num_heads, head_dim)
                result = torch.nested.nested_tensor([x.expand(-1, num_heads, t.size(-1))
                                                    for x in t.unbind()], dtype=torch.float32)
            else:
                result = t.to(torch.float32)
            return result

        query_expanded = _broadcast(query, expand_q_batch, expand_q_num_heads).transpose(1, 2)
        key_expanded = _broadcast(key, expand_k_batch, expand_k_num_heads).transpose(1, 2)
        value_expanded = _broadcast(value, expand_v_batch, expand_v_num_heads).transpose(1, 2)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with sdpa_kernel(backends=[kernel]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query_expanded.contiguous(), key_expanded.contiguous(), value_expanded.contiguous(),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1.5e-3, rtol=1e-2)

    @skipIfCppFakeTensor("no nested tensor support")
    @unittest.skipIf(not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Fused SDPA was not built for this system")
    def test_fused_kernels_nested_broadcasting_query_dense(self, device):
        rand_nested_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.float32)
        batch, num_heads, head_dim, head_dim_v = 32, 16, 64, 96
        seq_lens = torch.randint(low=1, high=32, size=(batch,)).tolist()
        q_shape = (1, 1, num_heads, head_dim)
        k_shape = SdpaShape(batch, num_heads, seq_lens, head_dim)
        v_shape = SdpaShape(batch, 1, seq_lens, head_dim_v)

        # create a dense query
        query = torch.randn(q_shape, device=device, dtype=torch.float32)
        key = rand_nested_tensor(k_shape)
        value = rand_nested_tensor(v_shape)

        # (1, 1, num_heads, head_dim) -> (batch, 1, num_heads, head_dim)
        query_expanded = torch.nested.nested_tensor([query.squeeze(0) for _ in range(batch)]).transpose(1, 2)
        # (batch, seq_lens, 1, head_dim) -> (batch, seq_lens, num_heads, head_dim)
        value_expanded = torch.nested.nested_tensor(
            [t.expand(-1, num_heads, head_dim_v) for t in value.unbind()]).transpose(1, 2)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query_expanded.contiguous(), key.contiguous(), value_expanded.contiguous(),
                attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous(), atol=1e-3, rtol=1e-2)

    @skipIfCppFakeTensor("no nested tensor support")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Does not support SDPA or pre-SM80 hardware")
    @parametrize("batch_size", [8, 32])
    @parametrize("max_seq_len_q", [32, 256])
    @parametrize("max_seq_len_kv", [32, 256])
    @parametrize("head_dim", [8, 40, 64, 160])
    @parametrize("dropout_p", [0.0, 0.1])
    @parametrize("dtype", [torch.float16])
    @parametrize("scale", [None, "l1"])
    @parametrize("is_causal", [True, False])
    @skipIfXpu(msg="Hardcoded CUDA padding-mask path on dropout>0 and CUDA-only flash NestedTensor; ported separately in torch-xpu-ops")
    def test_flash_attention_vs_math_ref_grads_nestedtensor(self, device, batch_size: int, max_seq_len_q: int, max_seq_len_kv: int,
                                                            head_dim: int, dropout_p: float, dtype: torch.dtype,
                                                            scale: str, is_causal: bool):
        if is_causal:
            # TODO we should support this
            self.assertRaisesRegex(RuntimeError, "Nested tensors for query / key are not supported when is_causal=True")
            return
        scale = scale if scale is None else (1 / head_dim)
        n_heads = 4
        seq_lens_q = torch.randint(low=1, high=max_seq_len_q, size=(batch_size,))
        # Set one entry to max length
        seq_lens_q[torch.randint(0, batch_size, size=(1,))] = max_seq_len_q
        seq_lens_kv = torch.randint(low=1, high=max_seq_len_kv, size=(batch_size,))
        seq_lens_kv[torch.randint(0, batch_size, size=(1,))] = max_seq_len_kv

        def rand_nt(sequence_list, num_heads, head_dim):
            tensors = [torch.rand((num_heads, seq_len, head_dim)) for seq_len in sequence_list]
            return torch.nested.nested_tensor(tensors, requires_grad=True, device=device, dtype=dtype)

        query = rand_nt(seq_lens_q, n_heads, head_dim)
        key = rand_nt(seq_lens_kv, n_heads, head_dim)
        value = rand_nt(seq_lens_kv, n_heads, head_dim)

        # Run the math kernel on low precision references
        query_ref_lp = query.detach().clone().requires_grad_(True)
        key_ref_lp = key.detach().clone().requires_grad_(True)
        value_ref_lp = value.detach().clone().requires_grad_(True)

        query_ref = query.detach().clone().to(torch.float32).requires_grad_(True)
        key_ref = key.detach().clone().to(torch.float32).requires_grad_(True)
        value_ref = value.detach().clone().to(torch.float32).requires_grad_(True)

        is_dropout = dropout_p > 0.0

        if not is_dropout:
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                out = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                # High Precision Math Reference
                with tf32_off():
                    out_ref = F.scaled_dot_product_attention(
                        query_ref, key_ref, value_ref, is_causal=is_causal, scale=scale)
                # Low Precision Math Reference
                out_lp_ref = F.scaled_dot_product_attention(
                    query_ref_lp, key_ref_lp, value_ref_lp, is_causal=is_causal, scale=scale)
        else:
            # Create real output
            output_tuple = torch.ops.aten._scaled_dot_product_flash_attention(
                query, key, value, dropout_p=dropout_p, is_causal=is_causal,
                scale=scale, return_debug_mask=is_dropout)
            out = output_tuple[0]
            dbug_mask = output_tuple[-1]

            query_padding_mask = torch.arange(max_seq_len_q).unsqueeze(0).expand(
                batch_size, max_seq_len_q
            ) < seq_lens_q.unsqueeze(-1)
            query_padding_mask = query_padding_mask.to("cuda")

            key_padding_mask = torch.arange(max_seq_len_kv).unsqueeze(0).expand(
                batch_size, max_seq_len_kv
            ) < seq_lens_kv.unsqueeze(-1)
            key_padding_mask = key_padding_mask.to("cuda")

            softmax_mask = self.convert_flash_attn_S_to_softmax(
                dbug_mask, max_seq_len_q, max_seq_len_kv, query_padding_mask, key_padding_mask, causal=is_causal)
            dropout_mask = softmax_mask >= 0
            # CK returns its random bytes, not a signed softmax; match CK's keep rule as the dense test does.
            if _is_rocm_ck_fa():
                dropout_mask = _ck_dropout_keep_mask(softmax_mask, dropout_p)
            nt_stack = [
                dropout_mask[batch, :, :seq_lens_q[batch], :seq_lens_kv[batch]]
                for batch in range(batch_size)
            ]
            nested_dropout_mask = torch.nested.nested_tensor(nt_stack)
            # High Precision Math Reference
            with tf32_off():
                out_ref = torch.ops.aten._scaled_dot_product_attention_math(
                    query_ref, key_ref, value_ref, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, dropout_mask=nested_dropout_mask)[0]
            # Low Precision Math Reference
            out_lp_ref = torch.ops.aten._scaled_dot_product_attention_math(
                query_ref_lp, key_ref_lp, value_ref_lp, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                dropout_mask=nested_dropout_mask)[0]

        upstream_grad = out.detach().clone().contiguous()

        out.backward(upstream_grad)
        with tf32_off():
            out_ref.backward(upstream_grad.to(out_ref.dtype))
        out_lp_ref.backward(upstream_grad.to(out_lp_ref.dtype))

        dropout_fudge_factor = 1.0 if dropout_p == 0.0 else 2.0
        check_out_and_grad(
            (out_ref, out_lp_ref, out),
            (query_ref, query_ref_lp, query),
            (key_ref, key_ref_lp, key),
            (value_ref, value_ref_lp, value),
            fudge_factors={
                'out': 1.5 * dropout_fudge_factor,
                'grad_query': 12.0 * dropout_fudge_factor,
                'grad_key': 1.5 * dropout_fudge_factor,
                'grad_value': 2.0 * dropout_fudge_factor,
            }
        )

class TestSDPAXpuOnly(NNTestCase):
    """ Used to test XPU only functionality of scaled_dot_product_attention
    Mostly migrate from TestSDPAAccelerator in test/test_transformers.py
    """
    hw_classification = HardwareClassification.XPU

    @parametrize("type", ["dense"])
    @parametrize("dropout", [0.0, 0.7])
    @parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.half])
    @skipIfTorchDynamo()
    def test_fused_sdp_choice_xpu(self, device, type: str, dropout: float, dtype: torch.dtype):
        # Migrate from test_fused_sdp_choice_cpu
        make_tensor = partial(rand_sdpa_tensor, type=type, device=device, dtype=dtype)
        size = SdpaShape(2, 8, 128, 64)
        q, k, v = make_tensor(size), make_tensor(size), make_tensor(size)
        if dtype not in [torch.float32, torch.bfloat16, torch.float16]:
            # only MATH support FP64
            expected = SDPBackend.MATH
        elif dropout == 0.0:
            # OVERRIDEABLE does not support dropout
            expected = SDPBackend.OVERRIDEABLE
        elif dtype in [torch.bfloat16, torch.float16] and PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU:
            expected = SDPBackend.FLASH_ATTENTION
        else:
            expected = SDPBackend.MATH
        self.assertEqual(
            torch._fused_sdp_choice(q, k, v, dropout_p=dropout),
            expected.value,
            f"expected {expected.name} backend",
        )

    @skipIfTorchDynamo()
    @parametrize("dropout", [0.0, 0.7])
    @parametrize("is_causal", [False, True])
    def test_fused_sdp_choice_nested_xpu(self, device, dropout: float, is_causal: bool):
        # Strided nested inputs run on the XPU nested flash fallback only for
        # forward-only, non-causal, dropout-free inputs; anything else must
        # stay on math, as it did before the nested registrations existed.
        make_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.half)
        size = SdpaShape(2, 8, [64, 96], 64)
        q = make_tensor(size).transpose(1, 2)
        k = make_tensor(size).transpose(1, 2)
        v = make_tensor(size).transpose(1, 2)
        # The nested flash fallback is BMG-only
        # (check_nested_flash_hardware_support), matching
        # PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU.
        if dropout == 0.0 and not is_causal and PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU:
            expected = SDPBackend.FLASH_ATTENTION
        else:
            expected = SDPBackend.MATH
        self.assertEqual(
            torch._fused_sdp_choice(q, k, v, dropout_p=dropout, is_causal=is_causal),
            expected.value,
            f"expected {expected.name} backend",
        )

    @skipIfTorchDynamo()
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_nested_fused_sdpa_vs_math_xpu(self, device, dtype: torch.dtype):
        # Exercises the XPU nested mem-efficient fallback on every XPU device
        # (including PVC CI) and the nested flash fallback on BMG, covering
        # ragged lengths and head broadcasting.
        q = torch.nested.nested_tensor(
            [torch.randn(s, 1, 64, device=device, dtype=dtype) for s in (1, 17, 64)]
        ).transpose(1, 2)
        k = torch.nested.nested_tensor(
            [torch.randn(s, 4, 64, device=device, dtype=dtype) for s in (1, 19, 48)]
        ).transpose(1, 2)
        v = torch.nested.nested_tensor(
            [torch.randn(s, 4, 64, device=device, dtype=dtype) for s in (1, 19, 48)]
        ).transpose(1, 2)
        refs = []
        for qi, ki, vi in zip(q.transpose(1, 2).unbind(), k.transpose(1, 2).unbind(), v.transpose(1, 2).unbind()):
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(
                    qi.transpose(0, 1).expand(4, -1, -1).unsqueeze(0).float(),
                    ki.transpose(0, 1).unsqueeze(0).float(),
                    vi.transpose(0, 1).unsqueeze(0).float(),
                ).squeeze(0).to(dtype)
            refs.append(ref)

        backends = [SDPBackend.EFFICIENT_ATTENTION]
        if PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU:
            backends.append(SDPBackend.FLASH_ATTENTION)
        atol, rtol = (1e-2, 1e-2) if dtype == torch.float16 else (2e-2, 2e-2)
        for backend in backends:
            with sdpa_kernel(backends=[backend]):
                out = F.scaled_dot_product_attention(q, k, v)
            for actual, ref in zip(out.unbind(), refs):
                self.assertEqual(actual, ref, atol=atol, rtol=rtol)

    @skipIfTorchDynamo()
    def test_nested_fallback_rejects_causal_and_dropout_xpu(self, device):
        # The XPU nested flash and mem-efficient fallbacks reject causal and
        # dropout inputs: the gates must steer them to math, or raise when
        # math is disabled, never into the per-constituent fallbacks.
        make_tensor = partial(rand_sdpa_tensor, type="nested", device=device, dtype=torch.half)
        size = SdpaShape(2, 8, [64, 96], 64)
        q = make_tensor(size).transpose(1, 2)
        k = make_tensor(size).transpose(1, 2)
        v = make_tensor(size).transpose(1, 2)
        # Assert the rejection warning as well as the error so the test shows
        # which gate fired: on BMG the causal/dropout gate itself, on PVC and
        # other XPU architectures the nested flash hardware gate (or the PVC
        # dropout / flash availability gate).
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, r"dropout|BMG G21/G31|flash attention"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.7, is_causal=False)
            with self.assertWarnsRegex(UserWarning, r"is_causal|BMG G21/G31|flash attention"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            with self.assertWarnsRegex(UserWarning, r"dropout"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.7, is_causal=False)
            with self.assertWarnsRegex(UserWarning, r"is_causal"):
                with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                    F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)

    def test_fused_inputs_dim_3_xpu(self, device):
        size = (2, 3, 8)
        q = torch.randn(size, device=device)
        k = torch.randn(size, device=device)
        v = torch.randn(size, device=device)
        masks = (
            None,
            torch.randn(3, 3, device=device),
            torch.randn(2, 3, 3, device=device),
        )

        for attn_mask in masks:
            normalized_mask = attn_mask
            while normalized_mask is not None and normalized_mask.dim() < 4:
                normalized_mask = normalized_mask.unsqueeze(0)
            with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
                self.assertEqual(
                    torch._fused_sdp_choice(q, k, v, attn_mask),
                    SDPBackend.OVERRIDEABLE.value,
                )
                expected = F.scaled_dot_product_attention(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    normalized_mask,
                ).squeeze(0)
                actual = F.scaled_dot_product_attention(q, k, v, attn_mask)

            self.assertEqual(actual, expected)

    def test_backends_set_to_math(self, device):
        dtype = torch.bfloat16
        q_shape = SdpaShape(1, 1, 8, 16)
        kv_shape = SdpaShape(1, 1, 12, 16)
        make_q = partial(torch.rand, q_shape, device=device, dtype=dtype)
        make_kv = partial(torch.rand, kv_shape, device=device, dtype=dtype)
        q, k, v = make_q(), make_kv(), make_kv()
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            self.assertTrue(torch._C._get_math_sdp_enabled())
            self.assertFalse(torch._C._get_overrideable_sdp_enabled())
            _ = F.scaled_dot_product_attention(q, k, v)

    def test_default_priority_order(self, device):
        # The default priority order of xpu is overridable, math, flash, efficient, cudnn
        # For xpu backend, we need to make sure that overridable > flash > math
        dtype = torch.bfloat16
        shape = SdpaShape(1, 1, 1, 1)
        make_tensor = partial(torch.rand, shape, device=device, dtype=dtype)
        t = make_tensor()
        # run sdp_choice to make sure priority_order is set by XPU default priority_order
        torch._fused_sdp_choice(t, t, t)
        from torch.nn.attention import _cur_sdpa_kernel_backends
        default_priority = _cur_sdpa_kernel_backends(with_priority=True)
        flash_index = default_priority.index(SDPBackend.FLASH_ATTENTION)
        overrideable_index = default_priority.index(SDPBackend.OVERRIDEABLE)
        math_index = default_priority.index(SDPBackend.MATH)
        self.assertTrue(overrideable_index < flash_index < math_index,
                        lambda msg: f"{msg}\nExpected overrideable < flash < math, got {overrideable_index}, {flash_index}, {math_index}")

    def test_onednn_attention_different_dk_dv(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=False)
        batch, num_heads, head_dim_k, head_dim_v = 32, 16, 128, 64
        q_shape = SdpaShape(batch, num_heads, 1, head_dim_k)
        k_shape = SdpaShape(batch, num_heads, 2, head_dim_k)
        v_shape = SdpaShape(batch, num_heads, 2, head_dim_v)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        with sdpa_kernel([SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

        with sdpa_kernel([SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

    def test_onednn_attention_fail_d576(self, device):
        # Test that onednn graph attention dispatching correctly bails out on d > 576
        b, h = 1, 2
        s_q, s_kv = 128, 128
        d_qk, d_v = 1024, 1024

        q = torch.randn(b, h, s_q, d_qk, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, h, s_kv, d_qk, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, h, s_kv, d_v, device=device, dtype=torch.bfloat16)

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel."):
                _ = F.scaled_dot_product_attention(q, k, v)

    def test_onednn_attention_broadcasted_input(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=False)
        batch, num_heads, seqlen, head_dim = 32, 16, 128, 32
        q_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        k_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        v_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        attn_mask_shape = (1, seqlen)
        attn_mask = make_tensor(attn_mask_shape)
        attn_mask = attn_mask.expand(1, 1, seqlen, seqlen)

        # test that we do not dispatch to onednn for an unsupported case
        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

    def test_onednn_attention_preserves_query_layout(self, device):

        def test_attention(permute_order: list[list[int]]):
            BHSqD = [4, 16, 256, 64]
            BHSkvD = [4, 16, 512, 64]

            shape_q = [BHSqD[idx] for idx in permute_order]
            shape_kv = [BHSkvD[idx] for idx in permute_order]
            reverse = [permute_order.index(idx) for idx in range(4)]
            q = torch.randn(*shape_q, dtype=torch.bfloat16, device=device, requires_grad=False).permute(reverse)
            k = torch.randn(*shape_kv, dtype=torch.bfloat16, device=device, requires_grad=False).permute(reverse)
            v = torch.randn(*shape_kv, dtype=torch.bfloat16, device=device, requires_grad=False).permute(reverse)
            self.assertEqual(q.shape, BHSqD)
            self.assertEqual(k.shape, BHSkvD)
            self.assertEqual(v.shape, BHSkvD)

            with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
                out = F.scaled_dot_product_attention(q, k, v)
            self.assertTrue(out.permute(permute_order).is_contiguous())

        permutable = [0, 1, 2]
        permute_orders = itertools.permutations(permutable)

        for permute_order in permute_orders:
            test_attention(list(permute_order) + [3])

    def test_onednn_attention_fused_kernels_safe_softmax(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=False)
        batch, num_heads, seqlen, head_dim = 32, 16, 32, 64
        q_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        k_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        v_shape = SdpaShape(batch, num_heads, seqlen, head_dim)
        query, key, value = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        attn_mask = torch.full((seqlen, seqlen), float('-inf'), device=device, dtype=torch.bfloat16)

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        self.assertEqual(actual.contiguous(), math_ref.contiguous().to(dtype), atol=1e-3, rtol=1e-2)

    @parametrize("type", ["dense"])
    @parametrize("is_contiguous", [True, False])
    def test_onednn_attention_fused_kernels_packed(self, device, type: str, is_contiguous: bool):
        make_tensor = partial(rand_sdpa_tensor, type=type, device=device, dtype=torch.float16, packed=True)

        batch_size, seq_len, num_heads, head_dim = 32, 64, 16, 64
        shape = SdpaShape(batch_size, num_heads, seq_len, head_dim)

        # Test Packed
        qkv = make_tensor(shape)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, num_heads, head_dim).transpose(1, 2)

        if is_contiguous:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = torch.nn.functional.scaled_dot_product_attention(
                query.contiguous(), key.contiguous(), value.contiguous(), attn_mask=None, dropout_p=0.0, is_causal=False)

        self.assertEqual(actual.contiguous(), math_ref.contiguous(), atol=2e-3, rtol=1e-2)

    @parametrize("fused_kernel", [SDPBackend.OVERRIDEABLE])
    @parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
    @parametrize("batch_size", [1])
    @parametrize("n_head", [[3, 1], [4, 2]])
    @parametrize("q_size", [1, 32, 77, 128, 144, 512])
    @parametrize("kv_size", [32, 77, 128, 144, 512])
    @parametrize("head_dim", [64])
    @parametrize("mask_type", [None, "causal", "float"])
    @parametrize("train", [True])
    @parametrize("layout", ["bshd", "bhsd"])
    @parametrize("enable_gqa", [True, False])
    def test_onednn_attention_vs_math(
        self,
        device,
        fused_kernel,
        dtype,
        batch_size,
        n_head,
        q_size,
        kv_size,
        head_dim,
        mask_type,
        train,
        layout,
        enable_gqa,
    ):
        tol = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)

        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=dtype, requires_grad=False)

        if enable_gqa:
            n_head_q, n_head_kv = n_head[0], n_head[1]
        else:
            n_head_q = n_head_kv = n_head[0]

        q_shape = SdpaShape(batch_size, n_head_q, q_size, head_dim)
        kv_shape = SdpaShape(batch_size, n_head_kv, kv_size, head_dim)
        q = make_tensor(q_shape)
        k = make_tensor(kv_shape)
        v = make_tensor(kv_shape)

        # (B, S, H, D) by default
        q = q.view(batch_size, q_size, n_head_q, head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_size, n_head_kv, head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_size, n_head_kv, head_dim).transpose(1, 2)
        if layout == "bhsd":
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()

        q2, k2, v2 = q.float(), k.float(), v.float()

        mask_shape = [batch_size, 1, q_size, kv_size]
        attn_mask = None
        is_causal = False
        if mask_type == "bool":
            attn_mask = torch.randint(0, 2, size=mask_shape, dtype=torch.bool, device=device)
        elif mask_type == "float":
            attn_mask = torch.randn(mask_shape, dtype=dtype, device=device)
        elif mask_type == "causal":
            is_causal = True

        attn_mask2 = attn_mask.float() if attn_mask is not None else None

        if train:
            q = q.detach().clone().requires_grad_(True)
            k = k.detach().clone().requires_grad_(True)
            v = v.detach().clone().requires_grad_(True)
            q2 = q2.detach().clone().requires_grad_(True)
            k2 = k2.detach().clone().requires_grad_(True)
            v2 = v2.detach().clone().requires_grad_(True)

        with sdpa_kernel(backends=[fused_kernel]):
            actual = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, enable_gqa=enable_gqa)

        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(
                q2, k2, v2, attn_mask=attn_mask2, dropout_p=0.0, is_causal=is_causal, enable_gqa=enable_gqa)

        if dtype in [torch.float16, torch.bfloat16]:
            math_ref = math_ref.to(dtype)

        self.assertEqual(actual, math_ref, atol=tol.atol, rtol=tol.rtol)

        if train:
            grad_out = torch.randn(
                batch_size, q_size, n_head_q, head_dim, device=device, dtype=dtype).transpose(1, 2)
            if layout == "bhsd":
                grad_out = grad_out.contiguous()
            actual.backward(grad_out)
            math_ref.backward(grad_out)

            grad_q_actual, grad_k_actual, grad_v_actual = q.grad, k.grad, v.grad
            grad_q_ref, grad_k_ref, grad_v_ref = q2.grad, k2.grad, v2.grad
            if dtype in [torch.float16, torch.bfloat16]:
                grad_q_ref = grad_q_ref.to(dtype)
                grad_k_ref = grad_k_ref.to(dtype)
                grad_v_ref = grad_v_ref.to(dtype)

            tol = Tolerances(3e-5, 5e-6)
            if dtype is torch.bfloat16:
                tol = Tolerances(5e-2, 5e-2)
            if dtype is torch.float16:
                tol = Tolerances(1e-2, 1e-2)

            self.assertEqual(grad_q_actual, grad_q_ref, atol=tol.atol, rtol=tol.rtol)
            self.assertEqual(grad_k_actual, grad_k_ref, atol=tol.atol, rtol=tol.rtol)
            self.assertEqual(grad_v_actual, grad_v_ref, atol=tol.atol, rtol=tol.rtol)

    @parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
    @parametrize("enable_gqa", [True, False])
    @parametrize("grad_out_type", ["sum", "head_broadcast"])
    def test_onednn_attention_backward_expanded_grad_out(self, device, dtype, enable_gqa, grad_out_type):
        tol = Tolerances(1.5e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)

        batch_size, n_head_q, seq_len, head_dim = 2, 4, 32, 64
        n_head_kv = 2 if enable_gqa else n_head_q
        make_tensor = partial(torch.randn, device=device, dtype=dtype)
        q = make_tensor(batch_size, n_head_q, seq_len, head_dim).requires_grad_(True)
        k = make_tensor(batch_size, n_head_kv, seq_len, head_dim).requires_grad_(True)
        v = make_tensor(batch_size, n_head_kv, seq_len, head_dim).requires_grad_(True)
        q2, k2, v2 = (t.detach().float().requires_grad_(True) for t in (q, k, v))

        with sdpa_kernel(backends=[SDPBackend.OVERRIDEABLE]):
            actual = F.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            math_ref = F.scaled_dot_product_attention(q2, k2, v2, enable_gqa=enable_gqa).to(dtype)

        if grad_out_type == "sum":
            actual.sum().backward()
            math_ref.sum().backward()
        else:
            grad_out = make_tensor(batch_size, 1, seq_len, head_dim).expand(-1, n_head_q, -1, -1)
            actual.backward(grad_out)
            math_ref.backward(grad_out)

        for grad, grad_ref in zip((q.grad, k.grad, v.grad), (q2.grad, k2.grad, v2.grad)):
            self.assertEqual(grad, grad_ref.to(dtype), atol=tol.atol, rtol=tol.rtol)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @parametrize("dtype", [torch.float32, torch.float64])
    def test_flash_attention_unsupport_dtypes(self, device, dtype):
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=False)
        batch, num_heads, seqlen, head_dim = 32, 16, 32, 64
        q_shape = SdpaShape(batch, seqlen, num_heads, head_dim)
        k_shape = SdpaShape(batch, seqlen, num_heads, head_dim)
        v_shape = SdpaShape(batch, seqlen, num_heads, head_dim)
        q, k, v = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                F.scaled_dot_product_attention(q, k, v)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    def test_flash_attention_headdim_size(self, device):
        dtype = torch.bfloat16
        make_tensor = partial(torch.rand, device=device, dtype=dtype, requires_grad=False)
        batch, num_heads, seqlen = 32, 2, 32

        max_supported_head_dim = 256
        q_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim)
        k_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim)
        v_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim)
        q, k, v = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            F.scaled_dot_product_attention(q, k, v)

        q_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim + 1)
        k_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim + 1)
        v_shape = SdpaShape(batch, seqlen, num_heads, max_supported_head_dim + 1)
        q, k, v = make_tensor(q_shape), make_tensor(k_shape), make_tensor(v_shape)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            with self.assertRaisesRegex(RuntimeError, "No available kernel"):
                F.scaled_dot_product_attention(q, k, v)

    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @parametrize("fused_kernel", [SDPBackend.FLASH_ATTENTION])
    @parametrize("dtype", [torch.half, torch.bfloat16])
    @parametrize("batch_size", [1, 4])
    @parametrize("n_head", [[3, 1], [10, 2]])
    @parametrize("q_size", [1, 32, 77, 128, 144, 512])
    @parametrize("kv_size", [32, 77, 128, 144, 512])
    @parametrize("head_dim", [64, 128, 192])
    @parametrize("mask_type", [None, "causal"])
    @parametrize("train", [True, False])
    @parametrize("layout", ["bshd", "bhsd"])
    @parametrize("enable_gqa", [True, False])
    @parametrize("dropout_p", [0.0, 0.5])
    @decorateIf(
        unittest.skip('Flash Attention V2 does not accept is_causal when seq_len_q != seq_len_k'),
        lambda p: p['mask_type'] == 'causal' and p['q_size'] != p['kv_size'],
    )
    def test_flash_attention_vs_math(
        self,
        device,
        fused_kernel,
        dtype,
        batch_size,
        q_size,
        kv_size,
        n_head,
        head_dim,
        mask_type,
        train,
        layout,
        enable_gqa,
        dropout_p,
    ):
        if mask_type == "causal" and q_size != kv_size:
            self.skipTest("Flash Attention V2 does not accept is_causal when seq_len_q != seq_len_k")

        tol = Tolerances(1e-5, 5e-6)
        if dtype is torch.bfloat16:
            tol = Tolerances(5e-2, 5e-2)
        if dtype is torch.float16:
            tol = Tolerances(1e-2, 1e-2)
        make_tensor = partial(rand_sdpa_tensor, type="dense", device=device, dtype=dtype, requires_grad=False)

        if enable_gqa:
            n_head_q, n_head_kv = n_head[0], n_head[1]
        else:
            n_head_q = n_head_kv = n_head[0]

        q_shape = SdpaShape(batch_size, n_head_q, q_size, head_dim)
        kv_shape = SdpaShape(batch_size, n_head_kv, kv_size, head_dim)
        q = make_tensor(q_shape)
        k = make_tensor(kv_shape)
        v = make_tensor(kv_shape)

        # (B, S, H, D) by default
        q = q.view(batch_size, q_size, n_head_q, head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_size, n_head_kv, head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_size, n_head_kv, head_dim).transpose(1, 2)
        if layout == "bhsd":
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()

        is_causal = False
        if mask_type == "causal":
            is_causal = True

        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2, k2, v2 = q2.float(), k2.float(), v2.float()

        if train:
            q = q.detach().clone().requires_grad_(True)
            k = k.detach().clone().requires_grad_(True)
            v = v.detach().clone().requires_grad_(True)
            q2 = q2.detach().clone().requires_grad_(True)
            k2 = k2.detach().clone().requires_grad_(True)
            v2 = v2.detach().clone().requires_grad_(True)

        is_dropout = dropout_p > 0.0

        if not is_dropout:
            with sdpa_kernel(backends=[fused_kernel]):
                actual = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=is_causal, enable_gqa=enable_gqa
                )

            with sdpa_kernel(backends=[SDPBackend.MATH]):
                math_ref = F.scaled_dot_product_attention(
                    q2,
                    k2,
                    v2,
                    dropout_p=0.0,
                    is_causal=is_causal,
                    enable_gqa=enable_gqa,
                )
        else:
            output_tuple = torch.ops.aten._scaled_dot_product_flash_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=is_causal,
                return_debug_mask=is_dropout,
            )
            actual = output_tuple[0]
            dbug_mask = output_tuple[-1]
            dropout_mask = dbug_mask >= 0

            # High Precision Math Reference
            math_ref = torch.ops.aten._scaled_dot_product_attention_math(
                q2,
                k2,
                v2,
                dropout_p=dropout_p,
                is_causal=is_causal,
                dropout_mask=dropout_mask,
                enable_gqa=enable_gqa,
            )[0]

        if dtype in [torch.float16, torch.bfloat16]:
            math_ref = math_ref.to(dtype)

        self.assertEqual(actual, math_ref, atol=tol.atol, rtol=tol.rtol)

        if train:
            grad = torch.randn_like(actual, requires_grad=False)
            actual.backward(grad)
            math_ref.backward(grad)

            grad_q_actual, grad_k_actual, grad_v_actual = q.grad, k.grad, v.grad
            grad_q_ref, grad_k_ref, grad_v_ref = q2.grad, k2.grad, v2.grad
            if dtype in [torch.float16, torch.bfloat16]:
                grad_q_ref = grad_q_ref.to(dtype)
                grad_k_ref = grad_k_ref.to(dtype)
                grad_v_ref = grad_v_ref.to(dtype)

            # Backward gradients have different numerical sensitivities;
            # apply per-gradient tolerances (cf. CUDA's fudge_factors).
            # dK and dV go through bf16 intermediate + GQA sum reduction;
            # dQ does not, so only relax those.
            _grad_tol_q = Tolerances(tol.atol, tol.rtol)
            _grad_tol_kv = Tolerances(tol.atol, tol.rtol)
            if dtype in (torch.float16, torch.bfloat16) and enable_gqa:
                _grad_tol_kv = Tolerances(tol.atol * 2, tol.rtol)
            self.assertEqual(
                grad_q_actual, grad_q_ref, atol=_grad_tol_q.atol, rtol=_grad_tol_q.rtol
            )
            self.assertEqual(
                grad_k_actual,
                grad_k_ref,
                atol=_grad_tol_kv.atol,
                rtol=_grad_tol_kv.rtol,
            )
            self.assertEqual(
                grad_v_actual,
                grad_v_ref,
                atol=_grad_tol_kv.atol,
                rtol=_grad_tol_kv.rtol,
            )

    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize("backend", [SDPBackend.OVERRIDEABLE, SDPBackend.MATH], name_fn=lambda b: b.name.lower())
    @parametrize("batch", [4, 64, 512, 18432])
    def test_sdpa_single_kv_token(self, device, batch, backend, dtype):
        # https://github.com/pytorch/pytorch/issues/203509: with a single key/value token,
        # SDPA returned NaN/Inf from finite fp16/bf16 inputs at large batch sizes.
        # The softmax over one key is exactly 1, so the output must equal v broadcast over the queries.
        torch.manual_seed(0)
        heads, seq_q, head_dim = 5, 14, 64
        q = torch.randn(batch, heads, seq_q, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, heads, 1, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, heads, 1, head_dim, device=device, dtype=dtype)
        with sdpa_kernel(backends=[backend]):
            out = F.scaled_dot_product_attention(q, k, v)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(out, v.expand_as(out))

class TestAttnBias(NNTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def run_test(
        self,
        device,
        make_q,
        make_kv,
        attn_bias=None,
        forw_tolerances: Tolerances | None = None,
        grad_tolerances: Tolerances | None = None,
        backend=None,
        causal_variant=None,
    ):
        if backend is not None:
            torch._dynamo.reset()

        query, key, value = make_q(), make_kv(), make_kv()
        query_prototype, key_prototype, value_prototype = query_key_value_clones(query, key, value)

        realized = attn_bias._materialize(device) if attn_bias is not None else None
        pytorch_output = scaled_dot_product_attention(
            query, key, value, attn_mask=realized, dropout_p=0.0, is_causal=False
        )

        sdpa_op = (
            torch.compile(scaled_dot_product_attention, backend=backend)
            if backend is not None
            else scaled_dot_product_attention
        )
        sdpa_output = sdpa_op(
            query_prototype,
            key_prototype,
            value_prototype,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
        )

        dOut = torch.randn_like(pytorch_output)
        pytorch_output.backward(dOut)
        sdpa_output.backward(dOut)

        # Use default assert_close tolerances for dtypes
        if forw_tolerances is None:
            forw_tolerances = Tolerances(atol=None, rtol=None)
        if grad_tolerances is None:
            grad_tolerances = Tolerances(atol=None, rtol=None)

        torch.testing.assert_close(pytorch_output, sdpa_output, rtol=forw_tolerances.rtol, atol=forw_tolerances.atol)
        torch.testing.assert_close(query.grad, query_prototype.grad, rtol=grad_tolerances.rtol, atol=grad_tolerances.atol)
        torch.testing.assert_close(key.grad, key_prototype.grad, rtol=grad_tolerances.rtol, atol=grad_tolerances.atol)
        torch.testing.assert_close(value.grad, value_prototype.grad, rtol=grad_tolerances.rtol, atol=grad_tolerances.atol)

    @parametrize("causal_variant", [CausalVariant.UPPER_LEFT, CausalVariant.LOWER_RIGHT])
    @parametrize(
        "shape",
        [(16, 16, 128, 128, 16), (16, 16, 128, 256, 32), (16, 16, 256, 128, 32), (1, 1, 23, 56, 15)],
    )
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @decorateIf(
        unittest.skip('Lower right causal mask will produce NaNs in the output when seq_len_q > seq_len_kv!'),
        lambda p: p['causal_variant'] == CausalVariant.LOWER_RIGHT and p['shape'][2] > p['shape'][3],
    )
    def test_causal_variants(self, device, causal_variant: CausalVariant, shape: list[tuple[int]]):
        make_tensor = partial(
            torch.rand, device=device, dtype=torch.float16, requires_grad=True
        )
        bsz, num_heads, seq_len_q, seq_len_kv, head_dim = shape
        make_q_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_q, head_dim))
        make_kv_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_kv, head_dim))
        if causal_variant == CausalVariant.LOWER_RIGHT and seq_len_q > seq_len_kv:
            self.skipTest(
                "Lower right causal mask will produce NaNs in the output when seq_len_q > seq_len_kv!"
            )

        forw_tol = Tolerances(1e-3, 1e-3)
        grad_tol = Tolerances(5e-3, 5e-3)

        if causal_variant == CausalVariant.UPPER_LEFT:
            attn_bias = causal_upper_left(seq_len_q, seq_len_kv)
        else:
            attn_bias = causal_lower_right(seq_len_q, seq_len_kv)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION,
                                   SDPBackend.FLASH_ATTENTION,
                                   SDPBackend.MATH,
                                   SDPBackend.CUDNN_ATTENTION]):
            self.run_test(device, make_q_tensor, make_kv_tensor, attn_bias, forw_tol, grad_tol, backend=None)

    @parametrize("causal_variant", [CausalVariant.UPPER_LEFT, CausalVariant.LOWER_RIGHT])
    @parametrize(
        "shape",
        [(16, 16, 128, 128, 16), (16, 16, 128, 256, 32), (16, 16, 256, 128, 32), (1, 1, 23, 56, 15)],
    )
    @skipIfTorchDynamo("This function already calls torch.compile.")
    @skipXPUIf(not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU, "XPU Flash Attention is not supported")
    @decorateIf(
        unittest.skip('Lower right causal mask will produce NaNs in the output when seq_len_q > seq_len_kv!'),
        lambda p: p['causal_variant'] == CausalVariant.LOWER_RIGHT and p['shape'][2] > p['shape'][3],
    )
    def test_causal_variants_compile(self, device, causal_variant: CausalVariant, shape: list[tuple[int]]):
        cnts = CompileCounterWithBackend("aot_eager")
        make_tensor = partial(
            torch.rand, device=device, dtype=torch.float16, requires_grad=True
        )

        bsz, num_heads, seq_len_q, seq_len_kv, head_dim = shape
        make_q_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_q, head_dim))
        make_kv_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_kv, head_dim))
        if causal_variant == CausalVariant.LOWER_RIGHT and seq_len_q > seq_len_kv:
            self.skipTest(
                "Lower right causal mask will produce NaNs in the output when seq_len_q > seq_len_kv!"
            )
        forw_tol = Tolerances(1e-3, 1e-3)
        grad_tol = Tolerances(5e-3, 5e-3)

        if causal_variant == CausalVariant.UPPER_LEFT:
            attn_bias = causal_upper_left(seq_len_q, seq_len_kv)
        else:
            attn_bias = causal_lower_right(seq_len_q, seq_len_kv)

        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION,
                                   SDPBackend.FLASH_ATTENTION,
                                   SDPBackend.MATH,
                                   SDPBackend.CUDNN_ATTENTION]):
            self.run_test(device, make_q_tensor, make_kv_tensor, attn_bias, forw_tol, grad_tol, backend=cnts)
        self.assertEqual(cnts.frame_count, 1, "Compiled graph should have 1 frame!")

    @parametrize("shape", [(16, 16, 128, 128, 16), (16, 16, 128, 256, 32), (16, 16, 256, 128, 32), (1, 1, 23, 56, 15)])
    def test_is_causal_equals_upper_left(self, device, shape: list[tuple[int]]):
        make_tensor = partial(
            torch.rand, device=device, dtype=torch.float16, requires_grad=True
        )

        bsz, num_heads, seq_len_q, seq_len_kv, head_dim = shape
        make_q_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_q, head_dim))
        make_kv_tensor = partial(make_tensor, SdpaShape(bsz, num_heads, seq_len_kv, head_dim))

        forw_tol = Tolerances(1e-3, 1e-3)

        query = make_q_tensor()
        key = make_kv_tensor()
        value = make_kv_tensor()
        attn_bias = causal_upper_left(seq_len_q, seq_len_kv)

        out_attn_bias = scaled_dot_product_attention(query, key, value, attn_mask=attn_bias, dropout_p=0.0)
        out_is_causal = scaled_dot_product_attention(query, key, value, is_causal=True, dropout_p=0.0)
        torch.testing.assert_close(out_attn_bias, out_is_causal, rtol=forw_tol.rtol, atol=forw_tol.atol)

    def test_is_causal_and_mask_fails(self, device):
        make_tensor = partial(
            torch.rand, device=device, dtype=torch.float16, requires_grad=True
        )
        make_q_tensor = partial(make_tensor, SdpaShape(16, 16, 128, 16))
        make_kv_tensor = partial(make_tensor, SdpaShape(16, 16, 128, 16))

        query = make_q_tensor()
        key = make_kv_tensor()
        value = make_kv_tensor()
        attn_bias = causal_upper_left(128, 128)

        with self.assertRaisesRegex(ValueError, "CausalBias should not be used with causal=True"):
            scaled_dot_product_attention(query, key, value, attn_mask=attn_bias, is_causal=True, dropout_p=0.0)

if NOTEST_CPU:
    device_types = ("cuda", "mps", "mtia")
else:
    device_types = ("cpu", "cuda", "mps", "mtia")

if TEST_XPU:
    device_types += ("xpu", )


instantiate_device_type_tests(TestTransformersAccelerator, globals(), only_for=device_types, allow_xpu=True)
instantiate_device_type_tests(TestSDPAFailureModes, globals(), only_for=device_types, allow_mps=True, allow_xpu=True)
instantiate_device_type_tests(TestSDPAGeneric, globals(), only_for=device_types, allow_mps=True, allow_xpu=True)
instantiate_device_type_tests(TestSDPAAccelerator, globals(), only_for=("cuda", "xpu"), allow_xpu=True)
instantiate_device_type_tests(TestSDPACPU, globals(), only_for=("cpu"))
instantiate_device_type_tests(TestAttnBias, globals(), only_for=device_types, allow_xpu=True)
instantiate_device_type_tests(TestSDPAXpuOnly, globals(), only_for="xpu", allow_xpu=True)

if __name__ == '__main__':
    run_tests()
