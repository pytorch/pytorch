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
C10_EXPORT bool is_cudnn_attention_decode_disabled();

#ifdef USE_ROCM
// gfx120x encodes grid.y/z in 16 bits, which caps batch size and num_heads.
// HIP rejects larger grids in hipLaunchKernel but not in the
// hipModuleLaunchKernel used by AOTriton and CK. Other ROCm archs have no
// such limit despite hipDeviceProp_t::maxGridSize reporting 65535.
constexpr int64_t kGfx120xMaxGridYZ = 65536;
bool is_gfx120x();
#endif

} // namespace sdp
