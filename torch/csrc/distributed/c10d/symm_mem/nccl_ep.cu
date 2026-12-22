#include <torch/csrc/distributed/c10d/symm_mem/nccl_ep.hpp>

#ifdef USE_NCCL_EP

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/util/safe_numerics.h>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#include <nccl_ep.h>

#include <limits>
#include <string_view>

namespace c10d::nccl_ep {

// Wraps an at::Tensor as ncclEpTensor_t. Holding the at::Tensor by value bumps
// its refcount, keeping the device buffer alive for the descriptor's lifetime
// and letting desc.sizes alias the Tensor's own shape buffer (no copy).
struct EpTensor {
    at::Tensor t;
    ncclEpTensor_t desc = NCCL_EP_TENSOR_INIT;

    explicit EpTensor(at::Tensor tensor) : t(std::move(tensor)) {
        TORCH_CHECK_VALUE(
            t.is_contiguous(),
            "nccl_ep tensors must be memory-contiguous (call .contiguous())");
        TORCH_CHECK_VALUE(t.dim() > 0, "nccl_ep tensor must have rank >= 1");
        desc.ndim = static_cast<unsigned int>(t.dim());
        desc.datatype = c10d::getNcclDataType(t.scalar_type());
        desc.data = t.data_ptr();
        // at::IntArrayRef stores int64_t; ncclEpTensor_t expects size_t. Bit
        // pattern matches on 64-bit platforms for positive values, and the
        // library only reads sizes. const_cast because the C header doesn't
        // const-qualify the pointer.
        static_assert(sizeof(size_t) == sizeof(int64_t));
        desc.sizes = const_cast<size_t*>(
            reinterpret_cast<const size_t*>(t.sizes().data()));
    }

    // Window-backed constructor: NCCL-EP reads via RDMA from the registered
    // ncclWindow instead of a plain device pointer (zero-copy path).
    EpTensor(ncclWindow_t win, uint64_t win_offset, at::Tensor tensor)
        : t(std::move(tensor)) {
        TORCH_CHECK_VALUE(
            t.is_contiguous(),
            "nccl_ep tensors must be memory-contiguous (call .contiguous())");
        TORCH_CHECK_VALUE(t.dim() > 0, "nccl_ep tensor must have rank >= 1");
        desc.ndim = static_cast<unsigned int>(t.dim());
        desc.datatype = c10d::getNcclDataType(t.scalar_type());
        desc.data = nullptr;
        desc.win_hdl = win;
        desc.win_offset = win_offset;
        static_assert(sizeof(size_t) == sizeof(int64_t));
        desc.sizes = const_cast<size_t*>(
            reinterpret_cast<const size_t*>(t.sizes().data()));
    }
};

// Returns an EpTensor for t. If t is backed by NCCLSymmetricMemory registered
// under group_name, uses the window + offset (zero-copy RDMA path); otherwise
// falls back to the plain device-pointer path.
static EpTensor make_ep_tensor(const at::Tensor& t, std::string_view group_name) {
    namespace sm = c10d::symmetric_memory;
    if (sm::is_symm_mem_tensor(t)) {
        // rendezvous() takes std::optional<std::string> (no null-termination
        // requirement); it is cached after the first collective call.
        auto symm_mem = sm::rendezvous(t, std::string(group_name));
        auto* nccl_sm =
            dynamic_cast<sm::NCCLSymmetricMemory*>(symm_mem.get());
        if (nccl_sm != nullptr) {
            ncclWindow_t win = nccl_sm->get_window();
            TORCH_CHECK(win != ncclWindow_t{}, "nccl_ep: NCCL symmetric memory window is null");
            // window base is the signal pad, not the data buffer.
            // data_ptr - buffer_ptr misses buffer_offset_ and points into the pad.
            const uint64_t offset = nccl_sm->get_window_offset() + static_cast<uint64_t>(t.storage_offset()) * t.element_size();
            return EpTensor(win, offset, t);
        }
    }
    return EpTensor(t);
}

#define NCCL_EP_CHECK(expr)                                             \
    do {                                                                \
        ncclResult_t _r = (expr);                                       \
        TORCH_CHECK(_r == ncclSuccess, "nccl_ep error: ", ncclGetErrorString(_r)); \
    } while (0)

// Translate the header's standalone layout enum to the library enum.
static ncclEpLayout_t to_nccl_layout(NcclEpLayout layout) {
    switch (layout) {
        case NcclEpLayout::ExpertMajor:
            return NCCL_EP_LAYOUT_EXPERT_MAJOR;
        case NcclEpLayout::RankMajor:
            return NCCL_EP_LAYOUT_RANK_MAJOR;
        case NcclEpLayout::Flat:
            return NCCL_EP_LAYOUT_FLAT;
        case NcclEpLayout::Unset:
            break; // not a valid dispatch layout
    }
    TORCH_CHECK(
        false, "nccl_ep: layout must be set; got ", static_cast<int64_t>(layout));
}

static ncclComm_t get_nccl_comm(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg) {
    auto device = c10::Device(at::kCUDA, at::cuda::current_device());
    return c10d::symmetric_memory::NCCLDevCommManager::get(device).get_comm(
        pg->getGroupName());
}

// Destructors are noexcept; a throwing CHECK would std::terminate. Warn
// instead of throwing as a defensive fallback.
static void warn_destroy_result(ncclResult_t r, const char* what) {
    if (r != ncclSuccess) {
        TORCH_WARN(what, " ignoring ", ncclGetErrorString(r));
    }
}

NcclEpGroup::~NcclEpGroup() {
    if (group) {
        warn_destroy_result(
            ncclEpGroupDestroy(reinterpret_cast<ncclEpGroup_t>(group)),
            "NcclEpGroup::~NcclEpGroup()");
        group = nullptr;
    }
}

NcclEpHandle::~NcclEpHandle() {
    if (handle) {
        warn_destroy_result(
            ncclEpHandleDestroy(reinterpret_cast<ncclEpHandle_t>(handle)),
            "NcclEpHandle::~NcclEpHandle()");
        handle = nullptr;
    }
}

c10::intrusive_ptr<NcclEpGroup> nccl_ep_create_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    int64_t num_experts,
    int64_t max_dispatch_tokens_per_rank,
    int64_t max_recv_tokens_per_rank,
    int64_t max_token_bytes,
    NcclEpHtFlow ht_flow) {
    const int64_t world_size = pg->getSize();
    constexpr int64_t kMaxUint = std::numeric_limits<unsigned int>::max();
    TORCH_CHECK_VALUE(
        world_size > 0 && num_experts > 0 && num_experts <= kMaxUint &&
            num_experts % world_size == 0,
        "nccl_ep: num_experts (",
        num_experts,
        ") must be in (0, ",
        kMaxUint,
        "] and divisible by world size (",
        world_size,
        ")");
    TORCH_CHECK_VALUE(
        max_dispatch_tokens_per_rank > 0 &&
            max_dispatch_tokens_per_rank <= kMaxUint,
        "nccl_ep: max_dispatch_tokens_per_rank (",
        max_dispatch_tokens_per_rank,
        ") must be in (0, ",
        kMaxUint,
        "]");
    TORCH_CHECK_VALUE(
        max_recv_tokens_per_rank > 0 && max_recv_tokens_per_rank <= kMaxUint,
        "nccl_ep: max_recv_tokens_per_rank (",
        max_recv_tokens_per_rank,
        ") must be in (0, ",
        kMaxUint,
        "]");
    TORCH_CHECK_VALUE(
        max_token_bytes > 0 && max_token_bytes <= kMaxUint,
        "nccl_ep: max_token_bytes (",
        max_token_bytes,
        ") must be in (0, ",
        kMaxUint,
        "]");
    const auto device_index = at::cuda::current_device();
    if (pg->hasBackendForDeviceType(at::kCUDA)) {
        auto backend = pg->getBackend(at::kCUDA);
        const auto name = backend->getBackendName();
        if (name == "nccl" || name == "nccl2" || name == "nccl-lazy") {
            // Publish a lazy NCCL communicator before looking it up.
            ::c10d::BarrierOptions barrier;
            barrier.device = c10::Device(at::kCUDA, device_index);
            barrier.device_ids = {device_index};
            barrier.timeout = backend->getBackendOptions()->timeout;
            barrier.asyncOp = true;
            auto work = backend->barrier(barrier);
            TORCH_CHECK_WITH(
                DistBackendError,
                work->wait(barrier.timeout),
                "Timed out initializing the NCCL EP communicator");
        }
    }
    ncclComm_t comm = get_nccl_comm(pg);
    const auto num_local_experts = num_experts / world_size;
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    config.num_experts = static_cast<unsigned int>(num_experts);
    config.max_dispatch_tokens_per_rank =
        static_cast<unsigned int>(max_dispatch_tokens_per_rank);
    config.max_recv_tokens_per_rank =
        static_cast<unsigned int>(max_recv_tokens_per_rank);
    config.max_token_bytes = static_cast<unsigned int>(max_token_bytes);
    config.rdma_buffer_size = NCCL_EP_AUTO;
    config.num_qp_per_rank = NCCL_EP_AUTO;
    config.num_channels = NCCL_EP_AUTO;
    config.ht_flow = static_cast<ncclEpHtFlow_t>(ht_flow);

    ncclEpGroup_t ep_group = nullptr;
    NCCL_EP_CHECK(ncclEpCreateGroup(&ep_group, comm, &config));

    auto result = c10::make_intrusive<NcclEpGroup>();
    result->group = ep_group;
    result->group_name = pg->getGroupName();
    result->num_local_experts = num_local_experts;
    result->world_size = world_size;
    result->max_dispatch_tokens_per_rank = max_dispatch_tokens_per_rank;
    result->max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    result->max_token_bytes = max_token_bytes;
    result->device = device_index;
    return result;
}

c10::intrusive_ptr<NcclEpHandle> nccl_ep_create_handle(
    const c10::intrusive_ptr<NcclEpGroup>& group,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter,
    NcclEpLayout layout,
    int64_t alignment) {
    TORCH_CHECK_TYPE(
        topk_idx.scalar_type() == at::kInt || topk_idx.scalar_type() == at::kLong,
        "topk_idx must have dtype int32 or int64, got ",
        topk_idx.scalar_type());
    TORCH_CHECK_VALUE(
        topk_idx.dim() == 2 && topk_idx.size(0) <= group->max_dispatch_tokens_per_rank,
        "topk_idx must be [num_tokens, top_k] with at most ",
        group->max_dispatch_tokens_per_rank,
        " tokens (max_dispatch_tokens_per_rank), got ",
        topk_idx.sizes());
    TORCH_CHECK_VALUE(
        alignment > 0 && alignment <= std::numeric_limits<int>::max() &&
            (alignment & (alignment - 1)) == 0,
        "expert alignment must be a positive power of two that fits in a signed int");
    TORCH_CHECK_VALUE(layout == NcclEpLayout::ExpertMajor || alignment == 1,
        "expert alignment is only supported for expert_major routing");
    if (alignment > 1) {
        constexpr int64_t kMaxSlots = std::numeric_limits<int>::max();
        const int64_t padding_per_expert = alignment - 1;
        // The SDK can add the worst-case padding to its signed receive budget.
        // Check by division before multiplying the number of experts by padding.
        TORCH_CHECK_VALUE(
            group->num_local_experts <=
                (kMaxSlots - group->max_recv_tokens_per_rank) / padding_per_expert,
            "expert alignment may overflow the NCCL EP receive-slot count");
        const int64_t unpadded_limit =
            kMaxSlots - group->num_local_experts * padding_per_expert;
        const int64_t top_k = topk_idx.size(1);
        // The scan sums padded counts before it compares them with the receive
        // budget. Bound incoming assignments even if routing exceeds that budget.
        TORCH_CHECK_VALUE(
            top_k > 0 && group->max_dispatch_tokens_per_rank <=
                unpadded_limit / group->world_size / top_k,
            "expert alignment may overflow the NCCL EP routing-slot count");
    }
    c10::cuda::CUDAGuard guard(group->device);
    TORCH_CHECK_VALUE(
        topk_idx.is_cuda() && topk_idx.get_device() == group->device,
        "Routing indices must be on the NCCL EP group's CUDA device");
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(
        !c10::cuda::isStreamCapturingMayInitCtx(stream),
        "nccl_ep_create_handle cannot be called during CUDA Graph capture");
    auto ep_group = reinterpret_cast<ncclEpGroup_t>(group->group);

    auto recv_total_counter = at::empty(
        {1}, topk_idx.options().dtype(at::kInt));

    // HT FLAT needs a live int32 counter to use the pec scan kernel; mixing
    // pec then nopec on a reused group has hit illegal-address in the nopec JIT.
    // Expert-major uses the library's internal counter; rank-major is LL-only.
    at::Tensor expert_counter;
    if (recv_expert_counter.has_value()) {
      expert_counter = *recv_expert_counter;
      TORCH_CHECK_VALUE(
          expert_counter.dim() == 1 &&
              expert_counter.scalar_type() == at::kInt &&
              expert_counter.device() == topk_idx.device() &&
              expert_counter.numel() == group->num_local_experts,
          "nccl_ep_create_handle: recv_expert_counter must be a 1D int32 tensor on ",
          topk_idx.device(),
          " with ",
          group->num_local_experts,
          " elements; got ",
          expert_counter.scalar_type(),
          " on ",
          expert_counter.device(),
          " with ",
          expert_counter.numel(),
          " elements");
    } else if (layout == NcclEpLayout::Flat) {
      TORCH_CHECK(
          group->num_local_experts > 0,
          "nccl_ep_create_handle: group has no local experts");
      expert_counter = at::zeros(
          {group->num_local_experts}, topk_idx.options().dtype(at::kInt));
    }

    EpTensor topk(topk_idx.to(at::kLong));
    EpTensor total(recv_total_counter);

    ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    layout_info.recv_total_counter = &total.desc;

    std::optional<EpTensor> counter;
    if (expert_counter.defined()) {
        counter.emplace(expert_counter);
        layout_info.expert_counters = &counter->desc;
    }

    ncclEpHandleConfig_t handle_config = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_config.dispatch_output_per_expert_alignment = static_cast<size_t>(alignment);
    ncclEpHandle_t ep_handle = nullptr;
    NCCL_EP_CHECK(ncclEpCreateHandle(
        &ep_handle, ep_group,
        to_nccl_layout(layout),
        &topk.desc,
        &layout_info,
        &handle_config,
        stream));

    return c10::make_intrusive<NcclEpHandle>(
        group,
        ep_handle,
        layout,
        group->group_name,
        std::move(topk.t),
        std::move(recv_total_counter),
        std::move(expert_counter));
}

static void check_handle_usable(const NcclEpHandle& handle) {
    TORCH_CHECK_WITH(
        DistBackendError,
        !handle.failed_update_topk_idx.defined(),
        "NCCL EP routing handle is unusable after a failed update");
}

void nccl_ep_update_handle(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter) {
    check_handle_usable(*handle);
    TORCH_CHECK_TYPE(
        topk_idx.scalar_type() == at::kInt || topk_idx.scalar_type() == at::kLong,
        "topk_idx must have dtype int32 or int64, got ",
        topk_idx.scalar_type());
    c10::cuda::CUDAGuard guard(handle->group->device);
    TORCH_CHECK_VALUE(
        topk_idx.sizes() == handle->topk_idx.sizes(),
        "Routing updates must preserve the original top-k shape");
    TORCH_CHECK_VALUE(
        topk_idx.device() == handle->topk_idx.device(),
        "Routing updates must preserve the original device");
    TORCH_CHECK_VALUE(
        handle->layout != NcclEpLayout::ExpertMajor ||
            (recv_expert_counter.has_value() && recv_expert_counter->defined()),
        "expert_major routing updates require per-expert token counts");
    at::Tensor expert_counter = recv_expert_counter.value_or(handle->recv_expert_counter);
    if (expert_counter.defined()) {
        TORCH_CHECK_VALUE(
            expert_counter.dim() == 1 && expert_counter.scalar_type() == at::kInt &&
                expert_counter.device() == topk_idx.device() &&
                expert_counter.numel() == handle->group->num_local_experts,
            "recv_expert_counter must be a 1D int32 tensor with one entry per local expert");
    }
    EpTensor topk(topk_idx.to(at::kLong));
    std::optional<EpTensor> total;
    if (handle->recv_total_counter.defined()) total.emplace(handle->recv_total_counter);
    std::optional<EpTensor> counter;
    if (expert_counter.defined()) counter.emplace(expert_counter);
    ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    layout_info.recv_total_counter = total ? &total->desc : nullptr;
    layout_info.expert_counters = counter ? &counter->desc : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    try {
        NCCL_EP_CHECK(ncclEpUpdateHandle(
            reinterpret_cast<ncclEpHandle_t>(handle->handle),
            &topk.desc,
            &layout_info,
            stream));
    } catch (...) {
        handle->failed_update_topk_idx = std::move(topk.t);
        handle->failed_update_expert_counter = std::move(expert_counter);
        throw;
    }
    handle->topk_idx = std::move(topk.t);
    handle->recv_expert_counter = std::move(expert_counter);
}

int64_t nccl_ep_handle_get_num_recv_tokens(
    const c10::intrusive_ptr<NcclEpHandle>& handle) {
    check_handle_usable(*handle);
    TORCH_CHECK(
        handle->recv_total_counter.defined(),
        "nccl_ep_handle_get_num_recv_tokens: handle has no recv_total_counter");
    c10::cuda::CUDAGuard guard(handle->group->device);
    // The counter is written by the metadata kernel launched in
    // ncclEpCreateHandle / ncclEpUpdateHandle on the current stream; item()
    // does a stream-correct synchronizing read.
    return handle->recv_total_counter.item<int32_t>();
}

static bool is_supported_dispatch_scale_dtype(at::ScalarType dtype) {
    switch (dtype) {
        case at::kByte:
        case at::kFloat:
        case at::kHalf:
        case at::kBFloat16:
        case at::kFloat8_e4m3fn:
        case at::kFloat8_e5m2:
            return true;
        default:
            return false;
    }
}

// libnccl_ep checks these shapes only with assert(), which Release builds
// compile out, so mismatches would become out-of-bounds device accesses.
// Combine inputs are not bounded here: they may be sliced to the device-side
// receive count.
static int64_t check_rows(
    const NcclEpHandle& handle,
    const at::Tensor& tokens,
    const char* name,
    bool mxfp8 = false) {
    TORCH_CHECK_VALUE(tokens.dim() == 2, name, " must be 2D, got ", tokens.sizes());
    const int64_t hidden_size = tokens.size(1);
    if (mxfp8) {
        TORCH_CHECK_VALUE(
            tokens.scalar_type() == at::kBFloat16,
            "MXFP8 combine requires BF16 tokens, got ", tokens.scalar_type());
        TORCH_CHECK_VALUE(
            hidden_size > 0 && hidden_size % 512 == 0,
            "MXFP8 combine hidden size must be a positive multiple of 512, got ",
            hidden_size);
    }
    // MXFP8 stores one payload byte per element and one scale byte per block of 32.
    const int64_t max_bytes = handle.group->max_token_bytes;
    int64_t row_bytes = 0;
    if (mxfp8) {
        const int64_t scale_bytes = hidden_size / 32;
        TORCH_CHECK_VALUE(
            !c10::add_overflows(hidden_size, scale_bytes, &row_bytes),
            name, " rows exceed max_token_bytes (", max_bytes, ")");
    } else {
        const int64_t elem_size = static_cast<int64_t>(tokens.element_size());
        TORCH_CHECK_VALUE(
            !c10::mul_overflows(hidden_size, elem_size, &row_bytes),
            name, " rows exceed max_token_bytes (", max_bytes, ")");
    }
    TORCH_CHECK_VALUE(
        row_bytes <= max_bytes,
        name, " rows are ", row_bytes, " bytes, above max_token_bytes (",
        max_bytes, ")");
    return row_bytes;
}

static void check_16b_aligned(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK_VALUE(
        tensor.numel() == 0 ||
            reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
        name, " data pointer must be 16-byte aligned");
}

static void check_weights(
    const at::Tensor& weights, int64_t top_k, bool expert_major, const char* name) {
    if (expert_major) {
        TORCH_CHECK_VALUE(
            weights.scalar_type() == at::kFloat && weights.dim() == 1,
            name, " must be float32 [slots], got ",
            weights.scalar_type(), " ", weights.sizes());
    } else {
        TORCH_CHECK_VALUE(
            weights.scalar_type() == at::kFloat &&
                weights.dim() == 2 && weights.size(1) == top_k,
            name, " must be float32 [slots, top_k] with top_k=", top_k,
            ", got ", weights.scalar_type(), " ", weights.sizes());
    }
}

static int64_t check_dispatch_shapes(
    const NcclEpHandle& handle,
    const at::Tensor& tokens,
    const std::optional<at::Tensor>& topk_weights,
    const at::Tensor& out_tokens,
    const std::optional<at::Tensor>& out_topk_weights,
    const std::optional<at::Tensor>& out_topk_idx) {
    const auto& topk = handle.topk_idx;
    const int64_t capacity = handle.group->max_recv_tokens_per_rank;
    const auto row_bytes = check_rows(handle, tokens, "tokens");
    TORCH_CHECK_VALUE(
        row_bytes > 0 && row_bytes % 16 == 0,
        "NCCL EP dispatch token rows must be a positive multiple of 16 bytes, got ",
        row_bytes);
    check_16b_aligned(tokens, "tokens");
    TORCH_CHECK_VALUE(
        tokens.size(0) == topk.size(0),
        "tokens must have one row per routed token (", topk.size(0), "), got ",
        tokens.size(0));
    if (topk_weights) {
        TORCH_CHECK_VALUE(
            topk_weights->scalar_type() == at::kFloat &&
                topk_weights->sizes() == topk.sizes(),
            "topk_weights must be float32 with the routing's shape ", topk.sizes(),
            ", got ", topk_weights->scalar_type(), " ", topk_weights->sizes());
    }
    TORCH_CHECK_VALUE(
        out_tokens.dim() == 2 && out_tokens.size(0) >= capacity &&
            out_tokens.size(1) == tokens.size(1) &&
            out_tokens.scalar_type() == tokens.scalar_type(),
        "out_tokens must have at least ", capacity,
        " rows (max_recv_tokens_per_rank) and match the token row width and "
        "dtype, got ", out_tokens.scalar_type(), " ", out_tokens.sizes());
    check_16b_aligned(out_tokens, "out_tokens");
    if (out_topk_weights) {
        check_weights(
            *out_topk_weights, topk.size(1),
            handle.layout == NcclEpLayout::ExpertMajor, "out_topk_weights");
        TORCH_CHECK_VALUE(
            out_topk_weights->size(0) >= capacity,
            "out_topk_weights must have at least ", capacity, " rows");
    }
    if (out_topk_idx) {
        TORCH_CHECK_VALUE(
            out_topk_idx->scalar_type() == at::kLong &&
                out_topk_idx->dim() == 2 && out_topk_idx->size(0) >= capacity &&
                out_topk_idx->size(1) == topk.size(1),
            "out_topk_idx must be int64 [>= ", capacity, ", ", topk.size(1), "], got ",
            out_topk_idx->scalar_type(), " ", out_topk_idx->sizes());
    }
    return row_bytes;
}

static void check_combine_shapes(
    const NcclEpHandle& handle,
    const at::Tensor& expert_tokens,
    const at::Tensor& out_tokens,
    const std::optional<at::Tensor>& topk_weights,
    const std::optional<at::Tensor>& out_topk_weights,
    bool mxfp8) {
    TORCH_CHECK_VALUE(
        !mxfp8 || handle.layout == NcclEpLayout::ExpertMajor,
        "MXFP8 combine requires expert_major routing");
    const auto& topk = handle.topk_idx;
    const auto row_bytes = check_rows(handle, expert_tokens, "expert_tokens", mxfp8);
    TORCH_CHECK_VALUE(
        row_bytes > 0 && row_bytes % 16 == 0,
        "NCCL EP combine token rows must be a positive multiple of 16 bytes, got ",
        row_bytes);
    check_16b_aligned(expert_tokens, "expert_tokens");
    TORCH_CHECK_VALUE(
        out_tokens.dim() == 2 && out_tokens.size(0) == topk.size(0) &&
            out_tokens.size(1) == expert_tokens.size(1) &&
            out_tokens.scalar_type() == expert_tokens.scalar_type(),
        "combine output must be [", topk.size(0), ", ", expert_tokens.size(1),
        "] with the expert token dtype, got ", out_tokens.scalar_type(),
        " ", out_tokens.sizes());
    check_16b_aligned(out_tokens, "out_tokens");
    if (topk_weights) {
        check_weights(
            *topk_weights, topk.size(1),
            handle.layout == NcclEpLayout::ExpertMajor, "topk_weights");
        TORCH_CHECK_VALUE(
            topk_weights->size(0) == expert_tokens.size(0),
            "topk_weights must have the same number of rows as expert_tokens (",
            expert_tokens.size(0), "), got ", topk_weights->size(0));
    }
    if (out_topk_weights) {
        TORCH_CHECK_VALUE(
            out_topk_weights->scalar_type() == at::kFloat &&
                out_topk_weights->sizes() == topk.sizes(),
            "out_topk_weights must be float32 with the routing's shape ",
            topk.sizes(), ", got ", out_topk_weights->scalar_type(), " ",
            out_topk_weights->sizes());
    }
}

static void check_device(const NcclEpHandle& handle, const at::Tensor& tensor) {
    TORCH_CHECK_VALUE(
        tensor.is_cuda() && tensor.get_device() == handle.group->device,
        "NCCL EP tensors must be on the group's CUDA device");
}

static void nccl_ep_dispatch_impl(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const std::optional<at::Tensor>& topk_weights,
    at::Tensor& out_tokens,
    std::optional<at::Tensor> out_topk_weights,
    std::optional<at::Tensor> out_topk_idx,
    bool backward,
    const std::optional<at::Tensor>& scales = std::nullopt,
    const std::optional<at::Tensor>& out_scales = std::nullopt,
    ncclEpDispQuant_t quant_recipe = NCCL_EP_DISP_QUANT_NONE) {
    TORCH_INTERNAL_ASSERT(
        scales.has_value() == (quant_recipe == NCCL_EP_DISP_QUANT_FWD) &&
        out_scales.has_value() == scales.has_value());
    check_handle_usable(*handle);
    c10::cuda::CUDAGuard guard(handle->group->device);
    const int64_t token_row_bytes = check_dispatch_shapes(
        *handle, tokens, topk_weights, out_tokens, out_topk_weights, out_topk_idx);
    if (scales) {
        TORCH_CHECK_VALUE(
            is_supported_dispatch_scale_dtype(scales->scalar_type()),
            "unsupported NCCL EP dispatch scale dtype: ", scales->scalar_type());
        TORCH_CHECK_VALUE(
            scales->dim() == 2 && scales->size(0) == tokens.size(0) &&
                out_scales->dim() == 2 &&
                out_scales->size(0) == out_tokens.size(0) &&
                out_scales->size(1) == scales->size(1) &&
                out_scales->scalar_type() == scales->scalar_type(),
            "scales must be [num_tokens, n] and out_scales [out_tokens rows, n] "
            "with matching dtype, got ", scales->scalar_type(), " ", scales->sizes(),
            " and ", out_scales->scalar_type(), " ", out_scales->sizes());
        const int64_t scale_elem_size = static_cast<int64_t>(scales->element_size());
        const int64_t max_bytes = handle->group->max_token_bytes;
        int64_t scale_row_bytes = 0;
        TORCH_CHECK_VALUE(
            !c10::mul_overflows(scales->size(1), scale_elem_size, &scale_row_bytes),
            "scale rows exceed max_token_bytes (", max_bytes, ")");
        TORCH_CHECK_VALUE(
            scale_row_bytes > 0 && scale_row_bytes % 16 == 0,
            "NCCL EP dispatch scale rows must be a positive multiple of 16 bytes, got ",
            scale_row_bytes);
        int64_t total_row_bytes = 0;
        TORCH_CHECK_VALUE(
            !c10::add_overflows(token_row_bytes, scale_row_bytes, &total_row_bytes) &&
                total_row_bytes <= max_bytes,
            "quantized dispatch rows are ",
            token_row_bytes, " + ", scale_row_bytes,
            " bytes, above max_token_bytes (", max_bytes, ")");
        check_16b_aligned(*scales, "scales");
        check_16b_aligned(*out_scales, "out_scales");
    }
    check_device(*handle, tokens);
    check_device(*handle, out_tokens);
    if (topk_weights) check_device(*handle, *topk_weights);
    if (out_topk_weights) check_device(*handle, *out_topk_weights);
    if (out_topk_idx) check_device(*handle, *out_topk_idx);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto ep_handle = reinterpret_cast<ncclEpHandle_t>(handle->handle);

    // topk_idx is bound to the handle at nccl_ep_create_handle time; the new
    // ncclEpDispatch API doesn't take it as a per-call input.
    // Quantized dispatch accepts rank-local allocations. Avoid implicit
    // window registration collectives when building their descriptors.
    std::optional<EpTensor> in_scales, out_scales_desc;
    if (scales) {
        check_device(*handle, *scales);
        check_device(*handle, *out_scales);
        in_scales.emplace(*scales);
        out_scales_desc.emplace(*out_scales);
    }
    EpTensor in_tokens =
        scales ? EpTensor(tokens) : make_ep_tensor(tokens, handle->group_name);
    std::optional<EpTensor> in_weights;
    if (topk_weights) in_weights.emplace(*topk_weights);
    // Output may also be symm_mem-backed (zero-copy RDMA write path).
    EpTensor out_tok =
        scales ? EpTensor(out_tokens) : make_ep_tensor(out_tokens, handle->group_name);
    std::optional<EpTensor> out_wts, out_idx;
    if (out_topk_weights) out_wts.emplace(*out_topk_weights);
    if (out_topk_idx) out_idx.emplace(*out_topk_idx);

    ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    inputs.tokens = &in_tokens.desc;
    inputs.scales = in_scales ? &in_scales->desc : nullptr;
    inputs.topk_weights = in_weights ? &in_weights->desc : nullptr;

    ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    outputs.tokens = &out_tok.desc;
    outputs.scales = out_scales_desc ? &out_scales_desc->desc : nullptr;
    outputs.topk_weights = out_wts ? &out_wts->desc : nullptr;
    outputs.topk_idx = out_idx ? &out_idx->desc : nullptr;

    ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
    config.quant_recipe = quant_recipe;
    config.pass_direction = backward ? NCCL_EP_BWD_PASS : NCCL_EP_FWD_PASS;

    NCCL_EP_CHECK(ncclEpDispatch(
        ep_handle, &inputs, &outputs,
        /*layout_info=*/nullptr,
        &config, stream));
}

void nccl_ep_dispatch(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const at::Tensor& topk_weights,
    at::Tensor& out_tokens,
    std::optional<at::Tensor> out_topk_weights,
    std::optional<at::Tensor> out_topk_idx) {
    nccl_ep_dispatch_impl(
        handle, tokens, topk_weights, out_tokens, out_topk_weights, out_topk_idx, false);
}

void nccl_ep_dispatch_backward(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    at::Tensor& out_tokens) {
    nccl_ep_dispatch_impl(
        handle, grad_tokens, std::nullopt, out_tokens, std::nullopt, std::nullopt, true);
}

static void nccl_ep_combine_impl(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& expert_tokens,
    at::Tensor& out_tokens,
    const std::optional<at::Tensor>& topk_weights,
    const std::optional<at::Tensor>& out_topk_weights,
    bool backward,
    ncclEpCombQuant_t quant_recipe = NCCL_EP_COMB_QUANT_NONE) {
    check_handle_usable(*handle);
    c10::cuda::CUDAGuard guard(handle->group->device);
    check_combine_shapes(
        *handle, expert_tokens, out_tokens, topk_weights, out_topk_weights,
        quant_recipe == NCCL_EP_COMB_QUANT_MXFP8);
    check_device(*handle, expert_tokens);
    check_device(*handle, out_tokens);
    if (topk_weights) check_device(*handle, *topk_weights);
    if (out_topk_weights) check_device(*handle, *out_topk_weights);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto ep_handle = reinterpret_cast<ncclEpHandle_t>(handle->handle);

    EpTensor in_tok = quant_recipe == NCCL_EP_COMB_QUANT_NONE
        ? make_ep_tensor(expert_tokens, handle->group_name)
        : EpTensor(expert_tokens);
    EpTensor out_tok(out_tokens);
    std::optional<EpTensor> in_weights, out_weights;
    if (topk_weights) in_weights.emplace(*topk_weights);
    if (out_topk_weights) out_weights.emplace(*out_topk_weights);

    ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    inputs.tokens = &in_tok.desc;
    inputs.topk_weights = in_weights ? &in_weights->desc : nullptr;

    ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    outputs.tokens = &out_tok.desc;
    outputs.topk_weights = out_weights ? &out_weights->desc : nullptr;

    ncclEpCombineConfig_t config = NCCL_EP_COMBINE_CONFIG_INIT;
    config.quant_recipe = quant_recipe;
    config.pass_direction = backward ? NCCL_EP_BWD_PASS : NCCL_EP_FWD_PASS;

    NCCL_EP_CHECK(ncclEpCombine(
        ep_handle, &inputs, &outputs, &config, stream));
}


void nccl_ep_combine(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& expert_tokens,
    at::Tensor& out_tokens) {
    nccl_ep_combine_impl(
        handle, expert_tokens, out_tokens, std::nullopt, std::nullopt, false);
}

void nccl_ep_combine_backward(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& grad_topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_topk_weights) {
    nccl_ep_combine_impl(
        handle, grad_tokens, out_tokens, grad_topk_weights, out_topk_weights, true);
}

void nccl_ep_dispatch_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const at::Tensor& scales,
    const at::Tensor& topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_scales,
    std::optional<at::Tensor> out_topk_weights,
    std::optional<at::Tensor> out_topk_idx) {
    nccl_ep_dispatch_impl(handle, tokens, topk_weights, out_tokens,
        out_topk_weights, out_topk_idx, false,
        scales, out_scales, NCCL_EP_DISP_QUANT_FWD);
}

void nccl_ep_dispatch_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& scales,
    at::Tensor& out_tokens,
    at::Tensor& out_scales) {
    nccl_ep_dispatch_impl(handle, grad_tokens, std::nullopt, out_tokens,
        std::nullopt, std::nullopt, true,
        scales, out_scales, NCCL_EP_DISP_QUANT_FWD);
}

void nccl_ep_combine_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& expert_tokens,
    at::Tensor& out_tokens) {
    nccl_ep_combine_impl(handle, expert_tokens, out_tokens, std::nullopt,
        std::nullopt, false, NCCL_EP_COMB_QUANT_MXFP8);
}

void nccl_ep_combine_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& grad_tokens,
    const at::Tensor& grad_topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_topk_weights) {
    nccl_ep_combine_impl(handle, grad_tokens, out_tokens, grad_topk_weights,
        out_topk_weights, true, NCCL_EP_COMB_QUANT_MXFP8);
}

} // namespace c10d::nccl_ep

#else // USE_NCCL_EP

namespace c10d::nccl_ep {

NcclEpGroup::~NcclEpGroup() = default;
NcclEpHandle::~NcclEpHandle() = default;

[[noreturn]] static void not_supported() {
    TORCH_CHECK(false, "PyTorch was not built with USE_NCCL_EP=1");
}

c10::intrusive_ptr<NcclEpGroup> nccl_ep_create_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>&,
    int64_t, int64_t, int64_t, int64_t, NcclEpHtFlow) {
    not_supported();
}

c10::intrusive_ptr<NcclEpHandle> nccl_ep_create_handle(
    const c10::intrusive_ptr<NcclEpGroup>&,
    const at::Tensor&,
    const std::optional<at::Tensor>&,
    NcclEpLayout,
    int64_t) {
    not_supported();
}

void nccl_ep_update_handle(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&,
    const std::optional<at::Tensor>&) {
    not_supported();
}

int64_t nccl_ep_handle_get_num_recv_tokens(
    const c10::intrusive_ptr<NcclEpHandle>&) {
    not_supported();
}

void nccl_ep_dispatch(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&, const at::Tensor&,
    at::Tensor&, std::optional<at::Tensor>, std::optional<at::Tensor>) {
    not_supported();
}

void nccl_ep_dispatch_backward(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&,
    at::Tensor&) {
    not_supported();
}

void nccl_ep_combine(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&,
    at::Tensor&) {
    not_supported();
}


void nccl_ep_combine_backward(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor&,
    at::Tensor&) {
    not_supported();
}

void nccl_ep_dispatch_quantized(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&,
    std::optional<at::Tensor>, std::optional<at::Tensor>) {
    not_supported();
}

void nccl_ep_dispatch_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&) {
    not_supported();
}

void nccl_ep_combine_quantized(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&, at::Tensor&) {
    not_supported();
}

void nccl_ep_combine_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>&,
    const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&) {
    not_supported();
}

} // namespace c10d::nccl_ep

#endif // USE_NCCL_EP
