# Owner(s): ["module: inductor"]
import contextlib
import functools
import importlib
import os
import sys
import unittest

import torch
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    preserves_device_selection,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    MI350_ARCH,
    skipIfRocmArch,
    TEST_WITH_ASAN,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import (
    _check_has_dynamic_shape,
    HAS_GPU,
    RUN_CPU,
)


importlib.import_module("filelock")

# Make the helper files in test/ importable
pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(pytorch_test_dir)
from inductor.test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
    add_test_failures,
    CommonTemplate,
    copy_tests,
    make_compile_fx_wrapper_with_dynamic_dim_assertions,
    run_and_get_cpp_code,
    run_and_get_triton_code,
    TestFailure,
)
from inductor.test_torchinductor_dynamic_shapes import (  # @manual
    make_dynamic_cls,
    test_failures as dynamic_shapes_test_failures,
)


# Checks for patterns in generated C++/Triton code to see if it's dynamic
def check_codegen(
    self: TestCase,
    model,
    example_inputs,
    kwargs=None,
    *,
    device: torch.types.Device,
    is_cpp_code: bool,
    copy_to_gpu: bool = True,
    assert_dynamic_dims=None,
):
    kwargs = kwargs or {}

    if is_cpp_code is False:
        if hasattr(model, "to"):
            model = model.to(device=device)

        def copy_fn(x):
            # preserve strides of the input on the device
            if not isinstance(x, torch.Tensor):
                return x
            return torch.empty_strided(
                x.size(), x.stride(), device=device, dtype=x.dtype
            ).copy_(x)

        if copy_to_gpu:
            example_inputs = tuple(copy_fn(x) for x in example_inputs)

    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    torch._inductor.metrics.reset()

    called = False

    def mark_called():
        nonlocal called
        called = True

    compile_fx_wrapper = make_compile_fx_wrapper_with_dynamic_dim_assertions(
        self,
        assert_dynamic_dims,
        example_inputs,
        kwargs,
        mark_called,
    )

    def run(*ex, **kwargs):
        return model(*ex, **kwargs)

    run = torch.compile(run, backend=compile_fx_wrapper, fullgraph=True)

    if is_cpp_code:
        _, code = run_and_get_cpp_code(run, *example_inputs, **kwargs)
        _check_has_dynamic_shape(self, code)
    else:
        code = run_and_get_triton_code(run, *example_inputs, **kwargs)
        self.assertTrue(
            "def triton" in code,
            lambda msg: f"{msg}\nFailed to find triton kernel\n{code}",
        )

    if not called:
        raise AssertionError("Ran graph without calling compile_fx")

    torch._dynamo.reset()


# xfail by default, set is_skip=True to skip
test_failures = {
    # histogramdd remains an external ATen call, so it emits no dynamic loop.
    "test_kwargs_dynamic_shapes": TestFailure(("cpu",)),
    #
    # PDL tests are CUDA SM90+ only, skip on CPU (generates Triton, not C++ code)
    #
    "test_pdl_mutation_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_pdl_template_and_delay_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    # dynamic shapes do not fold the final reduction into a mix order reduction
    "test_pdl_kernel_after_folded_reduction_waits_dynamic_shapes": TestFailure(
        ("cuda",)
    ),
    #
    # A symbolic rnumel defeats should_use_persistent_reduction for BOTH halves
    # of the model, so the parent stops emitting triton_per_ and the
    # persistent-vs-looped contrast the test asserts no longer exists.
    #
    "test_regional_codegen_only_config_cpp_wrapper_dynamic_shapes": TestFailure(
        ("cuda", "xpu"), is_skip=True
    ),
    #
    # Failed to find dynamic for loop variable (no kernels generated)
    #
    "test_fft_real_input_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_fft_real_input_real_output_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_to_device_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_as_strided_on_views_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_resize_overlapping_strides_dynamic_shapes": TestFailure(
        ("cpu",), is_skip=True
    ),
    "test_as_strided_on_split_view_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_normal_fallback_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_cat_empty_1d_negative_dim_zero_output_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_scatter_empty_index_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    #
    # Failed to find dynamic for loop variable:
    #
    "test_complex_conv2d_conj_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_conv1d_with_permute_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_triton_argmin_argmax_transpose_logical_index_dynamic_shapes": TestFailure(
        ("cpu",), is_skip=True
    ),
    "test_view_as_complex_non_contiguous_dynamic_shapes": TestFailure(("cpu",)),
    # all dims are size 1, so there is no symbolic loop bound
    "test_index_put_duplicate_indices_single_element_dynamic_shapes": TestFailure(
        ("cpu",)
    ),
    # XPU always convert conv1d to conv2d and can not match the expected codegen result.
    "test_conv1d_depthwise_dynamic_shapes": TestFailure(("xpu",), is_skip=True),
    "test_arange1_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange2_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange3_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange4_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange6_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange7_dynamic_shapes": TestFailure(("cpu",)),
    "test_arange9_dynamic_shapes": TestFailure(("cpu",)),
    "test_clamp_type_promotion_dynamic_shapes": TestFailure(("cpu",)),
    "test_conv2d_channels_last_dynamic_shapes": TestFailure(("cpu",)),
    "test_conv3d_dynamic_shapes": TestFailure(("cpu",)),
    "test_conv3d_channels_last_use_block_ptr_False_dynamic_shapes": TestFailure(
        ("cpu",)
    ),
    "test_expand_dynamic_shapes": TestFailure(("cpu",)),
    "test_expand_implicit_kwarg_dynamic_shapes": TestFailure(("cpu",)),
    "test_full_boolean_dynamic_shapes": TestFailure(("cpu",)),
    "test_glu_dynamic_shapes": TestFailure(("cpu",)),
    "test_isinf2_dynamic_shapes": TestFailure(("cpu",)),
    "test_linspace1_dynamic_shapes": TestFailure(("cpu",)),
    "test_masked_scatter_dynamic_shapes": TestFailure(("cpu",)),
    "test_stack_dynamic_shapes": TestFailure(("cpu",)),
    "test_tensor2_dynamic_shapes": TestFailure(("cpu",)),
    "test_tensor3_dynamic_shapes": TestFailure(("cpu",)),
    "test_to_device_constant_dynamic_shapes": TestFailure(("cpu",)),
    "test_to_device_constant_view_size_2_view_reshape_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_to_device_constant_view_size_64_view_slice_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_to_device_constant_view_size_64_view_transpose_dynamic_shapes": TestFailure(
        ("cpu",)
    ),
    "test_upsample_nearest2d_backward_dynamic_shapes": TestFailure(("cpu",)),
    "test_views3_dynamic_shapes": TestFailure(("cpu",)),
    "test_views4_dynamic_shapes": TestFailure(("cpu",)),
    "test_zeros_dynamic_shapes": TestFailure(("cpu",)),
    "test_uint_dynamic_shapes": TestFailure(("cpu",)),
    "test_issue102546_dynamic_shapes": TestFailure(("cpu",)),
    "test_repeat_as_strided_dynamic_shapes": TestFailure(("cpu",)),
    "test_mul_index_expr_dynamic_shapes": TestFailure(("cpu",)),
    "test_flip_cat_dynamic_shapes": TestFailure(("cpu",)),
    "test_flip_zero_dim_dynamic_shapes": TestFailure(("cpu",)),
    "test_flip_zero_dim_backward_dynamic_shapes": TestFailure(("cpu",)),
    "test_scatter_empty_index_scalar_dynamic_shapes": TestFailure(("cpu",)),
    "test_pad_single_dynamic_shapes": TestFailure(("cpu",)),
    "test_slice_scatter_dtype_consistency_dynamic_shapes": TestFailure(
        (
            "cpu",
            "mps",
        )
    ),
    "test_embedding_sparse_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    #
    # Failed to find for loop/triton kernel:
    #
    # Fallback ops (data-dependent output size) route to ATen eager — no
    # Triton kernel or C++ loop is generated, so dynamic-shape codegen check fails.
    "test_bincount_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_bincount_with_weights_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_bincount_with_int_weights_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_bincount_empty_with_weights_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_unique_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_unique_dim_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_unique_consecutive_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_unique_dim_consecutive_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    # test_amp_update_scale does not use self.common(), so check_codegen() is
    # never triggered — the test calls torch.compile() directly and passes.
    # No TestFailure entry needed.
    "test_complex_fallback_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_adaptive_avg_pool2d2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_linalg_eig_stride_consistency_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_adaptive_max_pool2d2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    # Unsupported XPU configurations still fall back to ATen eager, so no
    # Triton kernel is generated.
    "test_max_pool2d_with_indices_backward2_dynamic_shapes": TestFailure(("xpu",)),
    "test_max_pool2d_with_indices_backward4_dynamic_shapes": TestFailure(("xpu",)),
    "test_max_pool2d_with_indices_backward5_dynamic_shapes": TestFailure(("xpu",)),
    "test_max_pool2d_with_indices_backward6_dynamic_shapes": TestFailure(("xpu",)),
    "test_argmax_to_float_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_avg_pool2d7_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_avg_pool2d_backward4_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_avg_pool3d_backward4_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_baddbmm_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_bmm2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_both_scalars_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_compar_dynamic_shapes": TestFailure(("cpu",)),
    "test_complex_from_real_imag_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_const_int32_to_float_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_conv_backward_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_conv_functional_bn_fuse_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_convolution2_dynamic_shapes": TestFailure(("cpu",)),
    "test_cumprod_zero_dim_dynamic_shapes": TestFailure(("cpu",)),
    "test_cummin_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_cumsum_dynamic_shapes": TestFailure(("cpu",)),
    "test_cumsum_no_mask_dynamic_shapes": TestFailure(("cpu",)),
    "test_cumsum_zero_dim_dynamic_shapes": TestFailure(("cpu",)),
    "test_div8_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_embedding_bag_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_empty1_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_empty2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_empty_strided_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_index_propagation_to_dtype_inf_dynamic_shapes": TestFailure(("cpu",)),
    "test_unsafe_chunk_empty_tensor_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_max_unpool_empty_output_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_bucketize_nd_tiling_False_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_nd_tiling_True_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_default_kwargs_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_int_uint8_uint8_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_int_int8_int8_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_int_int16_int16_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_int_int32_int32_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_int_int64_int64_dynamic_shapes": TestFailure(("cpu",)),
    "test_searchsorted_dynamic_shapes": TestFailure(("cpu",)),
    "test_searchsorted_expanded_boundaries_zero_stride_dynamic_shapes": TestFailure(
        ("cpu",)
    ),
    "test_bucketize_expanded_boundaries_zero_stride_dynamic_shapes": TestFailure(
        ("cpu",)
    ),
    "test_like_rands_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_like_rands_sliced_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_linspace2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_linspace3_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_linspace4_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_logcumsumexp_dynamic_shapes": TestFailure(("cpu",)),
    "test_logcumsumexp_zero_dim_dynamic_shapes": TestFailure(("cpu",)),
    "test_misaligned_address_issue1_dynamic_shapes": TestFailure(("cpu",)),
    "test_mm_views_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_new_empty_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_new_empty_strided_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_new_ones_dynamic_shapes": TestFailure(("cpu",)),
    "test_pointwise_airy_ai_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_digamma_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_gammainc_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_gammaincc_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_i0e_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_i1e_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_modified_bessel_k0_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_modified_bessel_k1_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_ndtri_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_polygamma_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_psi_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_scaled_modified_bessel_k0_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_scaled_modified_bessel_k1_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_spherical_bessel_j0_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_zeta_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_chebyshev_polynomial_t_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_chebyshev_polynomial_u_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_chebyshev_polynomial_v_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_chebyshev_polynomial_w_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_shifted_chebyshev_polynomial_t_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_shifted_chebyshev_polynomial_u_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_shifted_chebyshev_polynomial_v_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_shifted_chebyshev_polynomial_w_dynamic_shapes": TestFailure(
        ("cuda", "xpu")
    ),
    "test_pointwise_hermite_polynomial_h_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_hermite_polynomial_he_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_laguerre_polynomial_l_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_pointwise_legendre_polynomial_p_dynamic_shapes": TestFailure(("cuda", "xpu")),
    "test_polar_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_add_complex7_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_add_complex8_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_add_complex9_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_randn_generator_dynamic_shapes": TestFailure(("cpu",)),
    "test_randn_like_empty_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_single_elem_dynamic_shapes": TestFailure(("cpu",)),
    "test_single_elem_indirect_dynamic_shapes": TestFailure(("cpu",)),
    "test_sort_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_sort_stable_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_sort_transpose_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_split_cumsum_dynamic_shapes": TestFailure(("cpu",)),
    "test_split_cumsum_low_prec_dynamic_shapes": TestFailure(("cpu",)),
    "test_split_cumprod_dynamic_shapes": TestFailure(("cpu",)),
    "test_split_cumprod_low_prec_dynamic_shapes": TestFailure(("cpu",)),
    "test_split_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_topk_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_unbind_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_uniform_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_views5_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_view_detach_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_view_on_aliased_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_linear_float64_dynamic_shapes": TestFailure(("cpu",)),
    "test_adaptive_avg_pool_with_output_size_0_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu")
    ),
    "test_zero_element_mutation_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_custom_op_3_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_cat_uint8_dynamic_shapes": TestFailure(
        ("cpu",)
    ),  # cat on uint8 input is using aten fallback on cpu
    #
    # Tests not using 'common' or directly calling 'assertEqual':
    #
    "test_arange5_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_cat_inplace_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_cat_of_loops_and_extern_kernel_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    # need to enable CL with dynamic shapes
    "test_scaled_dot_product_efficient_attention_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_dropout_deterministic_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_dropout_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_dtype_mismatch_issue_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_forced_buffer_realize_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_tmp_not_defined_issue3_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_gather2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_inplace_add_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_inplace_mixed_dtype_ops_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_input_mutation1_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_input_mutation2_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_input_mutation3_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_input_mutation4_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_kernel_names_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_lerp_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_linear_buffer_reuse_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_list_clearing_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_dropout_trivial_1_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_dropout2_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_dropout3_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_masked_fill_promotion_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_min_max_reduction_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_multi_gpu_recompile_on_index_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_output_strides_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_pow3_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu"), is_skip=True),
    "test_profiler_mark_wrapper_call_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_rand_like_deterministic_combo_kernels_False_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_rand_like_deterministic_combo_kernels_True_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_repeat_interleave_2_dynamic_shapes": TestFailure(("cpu",)),
    "test_slice_mutation2_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_strided_inputs_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_transposed_propagates_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_require_stride_expanded_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_unspec_inputs_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_zero_dim_reductions_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_sdpa_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    "test_sdpa_unaligned_mask_dynamic_shapes": TestFailure(("cpu",), is_skip=True),
    #
    # The following tests do not support dynamic shapes yet:
    #
    "test_cudnn_rnn_dynamic_shapes": TestFailure(("cuda",)),
    # test_roi_align uses torchvision, which doesn't work with dynamic shapes
    "test_roi_align_dynamic_shapes": TestFailure(("cpu", "cuda", "xpu")),
    "test_aliased_buffer_reuse_dynamic_shapes": TestFailure(("cpu",)),
    # The input of this case has only 1 elements
    "test_mutations_loop_fusion_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    # Refinement means we don't actually generate dynamic shapes (but only on
    # cpu apparently?!)
    "test_nonzero_unbacked_refinement_dynamic_shapes": TestFailure(("cpu",)),
    # The scalar (1,) case intentionally does not generate dynamic code.
    "test_floordiv_int_min_neg_one_cpu_dynamic_shapes": TestFailure(("cpu",)),
    "test_bucketize_scalar_various_values_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
    "test_bucketize_scalar_with_options_dynamic_shapes": TestFailure(
        ("cpu", "cuda", "xpu"), is_skip=True
    ),
}

add_test_failures(test_failures, dynamic_shapes_test_failures)

if not TEST_WITH_ROCM:
    HAS_MKLDNN = torch.backends.mkldnn.is_available()
    test_failures.update(
        {
            "test_custom_op_fixed_layout_sequential_dynamic_shapes": TestFailure(
                ("cuda",) if HAS_MKLDNN else ("cpu", "cuda", "xpu")
            ),
        }
    )

DynamicShapesCodegenCommonTemplate = make_dynamic_cls(
    CommonTemplate, xfail_prop="_expected_failure_codegen_dynamic"
)


class DynamicShapesCodegenTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._triton_assert_stack = contextlib.ExitStack()
        cls._triton_assert_stack.enter_context(
            config.patch(
                {
                    "test_configs.runtime_triton_dtype_assert": True,
                    "test_configs.runtime_triton_shape_assert": True,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._triton_assert_stack.close()
        super().tearDownClass()

    @property
    def device(self):
        return self.device_type


if RUN_CPU:

    class DynamicShapesCodegenCpuTests(TestCase):
        hw_classification = HardwareClassification.CPU
        maxDiff = None
        device = "cpu"

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_rejects_specialized_dim(self):
            def fn(x):
                if x.size(0) == 3:
                    return x + 1
                return x - 1

            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Expected user tensor input 0 dim 0 to be dynamic",
            ):
                self.common(
                    fn,
                    (torch.randn(3, 4),),
                    assert_dynamic_dims={0: (0, 1)},
                )

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_indexes_user_inputs_not_parameters(self):
            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.randn(4))
                    self.register_buffer("bias", torch.randn(4))

                def forward(self, x):
                    return x + self.weight + self.bias

            self.common(
                Model(),
                (torch.randn(3, 4),),
                assert_dynamic_dims={0: (0,)},
            )

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_preserves_keyword_input_order(self):
            def fn(*, z, a):
                if z.size(0) == 3:
                    return z.sum() + a
                return z.sum() - a

            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Expected user tensor input 0 dim 0 to be dynamic",
            ):
                self.common(
                    fn,
                    (),
                    kwargs={"z": torch.randn(3, 4), "a": torch.randn(5, 4)},
                    assert_dynamic_dims={0: (0,)},
                )

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_rejects_eliminated_input(self):
            def fn(x, y):
                return y + 1

            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Expected user tensor input 0 to be present in the Dynamo graph",
            ):
                self.common(
                    fn,
                    (torch.randn(3, 4), torch.randn(5, 4)),
                    assert_dynamic_dims={0: (0,)},
                )

        @torch._dynamo.config.patch(assume_static_by_default=False)
        def test_assert_dynamic_dims_sorts_positional_inputs_numerically(self):
            def fn(*xs):
                result = xs[10].sum()
                if xs[2].size(0) == 4:
                    result = result + xs[2].sum()
                for i, x in enumerate(xs):
                    if i not in (2, 10):
                        result = result + x.sum()
                return result

            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Expected user tensor input 2 dim 0 to be dynamic",
            ):
                self.common(
                    fn,
                    tuple(torch.randn(i + 2, 4) for i in range(11)),
                    assert_dynamic_dims={2: (0,)},
                )

        def common(
            self,
            model,
            example_inputs,
            kwargs=None,
            assert_dynamic_dims=None,
            **_rest,
        ):
            return check_codegen(
                self=self,
                model=model,
                example_inputs=example_inputs,
                device=self.device,
                kwargs=kwargs,
                is_cpp_code=torch._inductor.config.cpu_backend == "cpp",
                assert_dynamic_dims=assert_dynamic_dims,
            )

    copy_tests(
        DynamicShapesCodegenCommonTemplate,
        DynamicShapesCodegenCpuTests,
        "cpu",
        test_failures,
    )


if not TEST_WITH_ASAN:

    class DynamicShapesCodegenGPUTests(
        DynamicShapesCodegenCommonTemplate, DynamicShapesCodegenTestCase
    ):
        hw_classification = HardwareClassification.ACCELERATOR
        maxDiff = None
        setUp = preserves_device_selection(TestCase.setUp)
        setUpClass = classmethod(
            preserves_device_selection(DynamicShapesCodegenTestCase.setUpClass.__func__)
        )

        def common(
            self,
            model,
            example_inputs,
            kwargs=None,
            copy_to_gpu=True,
            assert_dynamic_dims=None,
            **_rest,
        ):
            return check_codegen(
                self=self,
                model=model,
                example_inputs=example_inputs,
                device=self.device,
                kwargs=kwargs,
                is_cpp_code=False,
                copy_to_gpu=copy_to_gpu,
                assert_dynamic_dims=assert_dynamic_dims,
            )

        def test_check_bounds_hoists_compound_symbolic_size(self, device):
            from torch._inductor.utils import run_and_get_code
            from torch.fx.experimental import _config as fx_config

            def f(x, idx):
                p = 1 + 15 * torch.sym_min(1, x.shape[0] // 64)
                ws = torch.zeros(p, 16, device=x.device)
                pid = torch.arange(x.shape[0], device=x.device) & (p - 1)
                return ws.index_put_((pid, idx), x, accumulate=True)

            x = torch.randn(128, device=device)
            idx = torch.randint(0, 16, (128,), device=device)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(idx, 0)
            with fx_config.patch(backed_size_oblivious=True), torch.no_grad():
                actual, codes = run_and_get_code(
                    torch.compile(f, fullgraph=True), x, idx
                )
            expected = f(x, idx)
            self.assertEqual(actual, expected)
            assert_lines = [
                line for line in codes[0].splitlines() if "device_assert" in line
            ]
            self.assertTrue(assert_lines)
            for line in assert_lines:
                self.assertNotIn("//", line)

    instantiate_device_type_tests(
        DynamicShapesCodegenGPUTests,
        globals(),
        allow_xpu=True,
        except_for="cpu",
    )

    # copy_tests used to consult `test_failures` per device suffix when
    # creating the GPU variant classes. instantiate_device_type_tests has
    # no equivalent mechanism, so re-attach the non-CPU xfail/skip markers
    # to the generated variant classes, matching the copy_tests semantics.
    # NB: the template tests are exposed on the variant classes through MRO
    # inheritance under their original (unsuffixed) names; wrapping a
    # variant's attribute only affects that variant, not the shared template
    # method used by the other device variants.
    for _name, _failure in test_failures.items():
        for _suffix in _failure.suffixes:
            if _suffix == "cpu":
                # CPU entries are applied by copy_tests above.
                continue
            _variant_cls = globals().get(
                f"DynamicShapesCodegenGPUTests{_suffix.upper()}"
            )
            _test = getattr(_variant_cls, _name, None)
            if _test is None:
                # Variant class not generated on this machine (e.g. no XPU).
                continue

            # unittest.expectedFailure mutates the test item in place on
            # Python >= 3.12, which would mark the shared template method for
            # every device variant. Bind the method into a per-variant copy
            # first (same technique as copy_tests) so the marker only applies
            # to this variant.
            @functools.wraps(_test)
            def _copy(self, _test=_test):
                return _test(self)

            _marker = (
                unittest.skip("Skipped!")
                if _failure.is_skip
                else unittest.expectedFailure
            )
            setattr(_variant_cls, _name, _marker(_copy))

    for _name in list(globals().keys()):
        if not _name.startswith("DynamicShapesCodegenGPUTests"):
            continue
        _cls = globals()[_name]
        _device = vars(_cls).get("_device_type_at_collection")
        if _device is not None:
            _cls._device_at_collection = _device
        if hasattr(_cls, "test_randint_distribution_dynamic_shapes"):
            # gfx950 shows a deterministic randint64 distribution mismatch
            # for high bounds.
            _cls.test_randint_distribution_dynamic_shapes = skipIfRocmArch(MI350_ARCH)(
                _cls.test_randint_distribution_dynamic_shapes
            )

    # The loops above leave these module-level names bound to test classes,
    # which the test loader would collect again under those names.
    _variant_cls = _cls = None


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if RUN_CPU or HAS_GPU:
        run_tests(needs="filelock")
