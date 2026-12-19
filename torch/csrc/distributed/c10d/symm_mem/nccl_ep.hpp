#pragma once

#include <ATen/ATen.h>
#include <c10/macros/Macros.h>
#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <functional>
#include <memory>
#include <optional>

namespace c10d::nccl_ep {

// Dispatch output layout. Values mirror ncclEpLayout_t (ep_enums.h); kept as a
// standalone enum so this header stays free of <nccl_ep.h> (the .cu maps it to
// the library enum). Unset (0) is the zero-init sentinel.
enum class NcclEpLayout : int64_t {
  Unset = 0,
  ExpertMajor = 1,
  RankMajor = 2,
  Flat = 3,
};

// Values mirror ncclEpHtFlow_t without exposing native headers here.
enum class NcclEpHtFlow : int64_t { Auto = 0, PushPull = 1, PullPush = 2 };

struct NcclEpCommState;
struct NcclEpHandleState;

struct NcclEpGroup : c10::intrusive_ptr_target {
  std::string group_name;
  int64_t num_local_experts{0};
  int64_t max_dispatch_tokens_per_rank{0};
  int64_t max_recv_tokens_per_rank{0};
  int64_t max_token_bytes{0};
  std::shared_ptr<NcclEpCommState> comm_state;

  NcclEpGroup(
      c10::DeviceIndex device,
      const c10::intrusive_ptr<::c10d::ProcessGroup>& pg);
  ~NcclEpGroup();
  void close();
};

struct NcclEpHandle : c10::intrusive_ptr_target {
  c10::intrusive_ptr<NcclEpGroup> group;
  std::shared_ptr<NcclEpHandleState> state;
  NcclEpLayout layout{NcclEpLayout::Unset}; // queried for output shapes
  std::string group_name; // for symm_mem zero-copy rendezvous lookup
  NcclEpHandle(
      c10::intrusive_ptr<NcclEpGroup> group,
      std::shared_ptr<NcclEpHandleState> state,
      NcclEpLayout layout,
      std::string group_name)
      : group(std::move(group)),
        state(std::move(state)),
        layout(layout),
        group_name(std::move(group_name)) {}
  ~NcclEpHandle();
};

TORCH_API void nccl_ep_release_process_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    bool abort);

TORCH_API c10::intrusive_ptr<NcclEpGroup> nccl_ep_create_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    int64_t num_experts,
    int64_t max_dispatch_tokens_per_rank,
    int64_t max_recv_tokens_per_rank,
    int64_t max_token_bytes,
    NcclEpHtFlow ht_flow = NcclEpHtFlow::Auto);

TORCH_API c10::intrusive_ptr<NcclEpHandle> nccl_ep_create_handle(
    const c10::intrusive_ptr<NcclEpGroup>& group,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter,
    NcclEpLayout layout,
    int64_t alignment = 1);

TORCH_API void nccl_ep_update_handle(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter);

TORCH_API int64_t nccl_ep_handle_get_num_recv_tokens(
    const c10::intrusive_ptr<NcclEpHandle>& handle);

// out_topk_idx is nullopt for expert-major layouts, which leave it
// unpopulated; out_topk_weights stays populated (1-D for expert-major, 2-D for
// flat) and is optional only for API symmetry.
TORCH_API void nccl_ep_dispatch(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const at::Tensor& topk_weights,
    at::Tensor& out_tokens,
    std::optional<at::Tensor> out_topk_weights,
    std::optional<at::Tensor> out_topk_idx);

TORCH_API void nccl_ep_dispatch_backward(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    at::Tensor& out_tokens);

TORCH_API void nccl_ep_combine(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& expert_tokens,
    at::Tensor& out_tokens);

TORCH_API void nccl_ep_combine_backward(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& grad_topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_topk_weights);

struct NcclEpCommBorrowForTestingState;

struct NcclEpCommBorrowForTesting {
  std::shared_ptr<NcclEpCommBorrowForTestingState> state;
  explicit NcclEpCommBorrowForTesting(
      std::shared_ptr<NcclEpCommBorrowForTestingState> state)
      : state(std::move(state)) {}
  ~NcclEpCommBorrowForTesting();
  void release();
};

TORCH_API void nccl_ep_set_pre_destroy_hook_for_testing(
    std::function<void()> hook);

TORCH_API std::shared_ptr<NcclEpCommBorrowForTesting>
nccl_ep_borrow_comm_for_testing(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg);

TORCH_API void nccl_ep_dispatch_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const at::Tensor& scales,
    const at::Tensor& topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_scales,
    std::optional<at::Tensor> out_topk_weights,
    std::optional<at::Tensor> out_topk_idx);

TORCH_API void nccl_ep_dispatch_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& scales,
    at::Tensor& out_tokens,
    at::Tensor& out_scales);

TORCH_API void nccl_ep_combine_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& expert_tokens,
    at::Tensor& out_tokens);

TORCH_API void nccl_ep_combine_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& grad_topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_topk_weights);

} // namespace c10d::nccl_ep
