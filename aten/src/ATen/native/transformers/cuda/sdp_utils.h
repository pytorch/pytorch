#pragma once

#include <ATen/Context.h>
#include <c10/macros/Macros.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>
#include <c10/macros/Export.h>

namespace sdp {

bool check_for_seq_len_1_nested_tensor(sdp_params const& params, bool debug);
SDPBackend select_sdp_backend(sdp_params const& kernel_params);
C10_EXPORT bool is_flash_attention_available();
C10_EXPORT bool can_use_flash_attention(sdp_params const& params, bool debug);
C10_EXPORT bool can_use_mem_efficient_attention(sdp_params const& params, bool debug);
C10_EXPORT bool can_use_cudnn_attention(sdp_params const& params, bool debug);
// Whether this build has mem-efficient kernels for compute capability cc.
bool mem_eff_attention_built_for_cc(int cc);
C10_EXPORT bool is_cudnn_attention_decode_disabled();

#ifdef USE_ROCM
// gfx12+ delivers workgroup IDs Y and Z as the two 16-bit halves of one
// register, which caps grid.y/z at 65536. HIP rejects larger grids only in
// hipLaunchKernel, not in the hipModuleLaunchKernel used by AOTriton. Other
// ROCm archs have no such limit despite hipDeviceProp_t::maxGridSize reporting
// 65535.
constexpr int64_t kGfx12MaxGridYZ = 65536;
bool is_gfx12_or_later();
// kGfx12MaxGridYZ on gfx12+, otherwise unlimited.
int64_t rocm_max_grid_yz();
#endif

} // namespace sdp
