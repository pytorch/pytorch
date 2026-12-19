#include <torch/csrc/distributed/c10d/symm_mem/nccl_ep.hpp>

#ifdef USE_NCCL_EP

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#include <nccl_ep.h>

#include <atomic>
#include <functional>
#include <limits>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace c10d::nccl_ep {

static_assert(
    static_cast<int>(NcclEpHtFlow::Auto) == NCCL_EP_HT_FLOW_AUTO &&
    static_cast<int>(NcclEpHtFlow::PushPull) == NCCL_EP_HT_FLOW_PUSH_PULL &&
    static_cast<int>(NcclEpHtFlow::PullPush) == NCCL_EP_HT_FLOW_PULL_PUSH);

static std::atomic<int64_t> next_abort_hook_id{0x4e434550 /* 'NCEP' */};
static std::atomic<bool> has_pre_destroy_hook{false};
static std::mutex pre_destroy_hook_mutex;
static std::shared_ptr<std::function<void()>> pre_destroy_hook;

struct NcclEpCommBorrowForTestingState {
    c10d::symmetric_memory::NCCLDevCommManager::CommBorrowGuard guard;
};

struct NcclEpHandleState {
    ncclEpHandle_t native_handle = nullptr;
    // The native handle keeps device pointers to these tensors.
    at::Tensor topk_idx;
    at::Tensor recv_total_counter;
    at::Tensor recv_expert_counter;
    std::atomic<bool> retired{false};
};

enum class ProcessGroupStatus : uint8_t { Open, Closing, Closed, Aborted };

struct NcclEpCommState {
    NcclEpCommState(
        c10::DeviceIndex device,
        const c10::intrusive_ptr<::c10d::ProcessGroup>& pg)
        : device(device), owner(pg) {}

    std::mutex mutex;
    const c10::DeviceIndex device;
    const c10::weak_intrusive_ptr<::c10d::ProcessGroup> owner;
    std::string group_name;
    ncclComm_t native_comm = nullptr;
    std::shared_ptr<std::atomic<ProcessGroupStatus>> pg_status;
    ncclEpGroup_t native_group = nullptr;
    bool closing = false;
    std::vector<std::shared_ptr<NcclEpHandleState>> handles;
    std::atomic<bool> retired{false};
};

struct NcclEpProcessGroupState {
    explicit NcclEpProcessGroupState(const c10::intrusive_ptr<::c10d::ProcessGroup>& pg)
        : owner(pg) {}

    c10::weak_intrusive_ptr<::c10d::ProcessGroup> owner;
    std::mutex mutex;
    std::shared_ptr<std::atomic<ProcessGroupStatus>> status =
        std::make_shared<std::atomic<ProcessGroupStatus>>(ProcessGroupStatus::Open);
    std::optional<int64_t> abort_hook_id;
    std::vector<std::shared_ptr<NcclEpCommState>> groups;
};

static std::mutex pg_states_mutex;

static auto& pg_states() {
    // Destroying the registry at interpreter exit could release live CUDA storage.
    static auto* states = new std::unordered_map<
        const ::c10d::ProcessGroup*, std::shared_ptr<NcclEpProcessGroupState>>;
    return *states;
}

static auto& retired_pg_states() {
    // Keep abandoned PG states (whose ProcessGroup already died) pinned until
    // process exit without leaving their raw ProcessGroup* key in pg_states(),
    // preventing ABA collisions when a new ProcessGroup reuses the address.
    static auto* retired =
        new std::vector<std::shared_ptr<NcclEpProcessGroupState>>;
    return *retired;
}

static std::mutex abandoned_handles_mutex;

static auto& abandoned_handles() {
    // Keep un-destroyed handle tensors pinned until process exit when the
    // native comm was retired before handles could be destroyed, even if the
    // PG itself was not marked Aborted (e.g. reconfigure or direct shutdown).
    static auto* abandoned =
        new std::vector<std::shared_ptr<NcclEpHandleState>>;
    return *abandoned;
}

static void pin_abandoned_handles(
    std::vector<std::shared_ptr<NcclEpHandleState>> handles) {
    if (handles.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(abandoned_handles_mutex);
    auto& pinned = abandoned_handles();
    pinned.reserve(pinned.size() + handles.size());
    for (auto& handle : handles) {
        pinned.push_back(std::move(handle));
    }
}

static void prune_expired_pg_states_locked(
    std::unordered_map<
        const ::c10d::ProcessGroup*,
        std::shared_ptr<NcclEpProcessGroupState>>& states) {
    auto& retired = retired_pg_states();
    std::erase_if(states, [&retired](auto& entry) {
        if (!entry.second->owner.expired()) {
            return false;
        }
        if (!entry.second->groups.empty()) {
            retired.push_back(std::move(entry.second));
        }
        return true;
    });
}

class NcclEpOperation {
 public:
    explicit NcclEpOperation(const c10::intrusive_ptr<NcclEpGroup>& group)
        : lock_(group->comm_state->mutex), guard_(group->comm_state->device) {
        auto& state = *group->comm_state;
        TORCH_CHECK_VALUE(
            state.native_group && !state.closing &&
                state.pg_status->load(std::memory_order_acquire) == ProcessGroupStatus::Open,
            "NCCL EP group is closed");
        auto borrow = c10d::symmetric_memory::NCCLDevCommManager::get(
                          c10::Device(at::kCUDA, state.device))
                          .try_borrow_comm(state.group_name, state.native_comm);
        TORCH_CHECK_VALUE(borrow.has_value(), "NCCL EP group is closed");
        comm_borrow_ = std::move(*borrow);
    }

    void check_device(const at::Tensor& tensor) const {
        TORCH_CHECK_VALUE(
            tensor.is_cuda() &&
                tensor.get_device() == guard_.current_device().index(),
            "NCCL EP tensors must be on the group's CUDA device");
    }

 private:
    std::unique_lock<std::mutex> lock_;
    c10::cuda::CUDAGuard guard_;
    c10d::symmetric_memory::NCCLDevCommManager::CommBorrowGuard comm_borrow_;
};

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

static void destroy_handle(NcclEpHandleState& handle) {
    if (auto native_handle = std::exchange(handle.native_handle, nullptr)) {
        NCCL_EP_CHECK(ncclEpHandleDestroy(native_handle));
    }
    handle.topk_idx.reset();
    handle.recv_total_counter.reset();
    handle.recv_expert_counter.reset();
}

static void wait_for_ranks(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    c10::DeviceIndex device) {
    const auto device_type = pg->hasBackendForDeviceType(at::kCUDA) ? at::kCUDA : at::kCPU;
    ::c10d::BarrierOptions barrier;
    if (device_type == at::kCUDA) {
        barrier.device = c10::Device(at::kCUDA, device);
        barrier.device_ids = {device};
    }
    // Native teardown runs on the host after the barrier has completed.
    barrier.asyncOp = false;
    // Keep internal EP fences out of ProcessGroup collective hooks.
    auto work = pg->hasBackendForDeviceType(device_type)
        ? pg->getBackend(device_type)->barrier(barrier)
        : pg->barrier(barrier);
    if (work) {
        work->wait();
    }
}

static void close_group(NcclEpCommState& state, bool drain_peers = false) {
    c10::intrusive_ptr<::c10d::ProcessGroup> pg;
    std::unique_lock<std::mutex> lock(state.mutex);
    if (!state.native_group || state.closing ||
        state.pg_status->load(std::memory_order_acquire) == ProcessGroupStatus::Aborted) {
        return;
    }
    c10::cuda::CUDAGuard guard(state.device);
    if (drain_peers) {
        pg = state.owner.lock();
        TORCH_CHECK_VALUE(pg, "NCCL EP process group is closed");
        // A backend callback can try to use this group during the fence.
        state.closing = true;
        lock.unlock();
        try {
            C10_CUDA_CHECK(cudaDeviceSynchronize());
            wait_for_ranks(pg, state.device);
        } catch (...) {
            lock.lock();
            state.closing = false;
            throw;
        }
        lock.lock();
        state.closing = false;
        if (!state.native_group ||
            state.pg_status->load(std::memory_order_acquire) == ProcessGroupStatus::Aborted) {
            return;
        }
    }
    if (C10_UNLIKELY(has_pre_destroy_hook.load(std::memory_order_acquire))) {
        std::shared_ptr<std::function<void()>> hook;
        {
            std::lock_guard<std::mutex> hook_lock(pre_destroy_hook_mutex);
            hook = pre_destroy_hook;
        }
        if (hook && *hook) {
            (*hook)();
        }
    }
    auto comm_borrow = c10d::symmetric_memory::NCCLDevCommManager::get(
                           c10::Device(at::kCUDA, state.device))
                           .try_borrow_comm(state.group_name, state.native_comm);
    if (!comm_borrow) {
        // The underlying communicator was already retired/aborted. Skip native
        // destroy calls to avoid use-after-free while pinning handle tensors
        // until process exit.
        state.native_group = nullptr;
        pin_abandoned_handles(std::exchange(state.handles, {}));
        return;
    }
    while (!state.handles.empty()) {
        destroy_handle(*state.handles.back());
        state.handles.pop_back();
    }
    auto native_group = std::exchange(state.native_group, nullptr);
    NCCL_EP_CHECK(ncclEpGroupDestroy(native_group));
}

NcclEpGroup::NcclEpGroup(
    c10::DeviceIndex device, const c10::intrusive_ptr<::c10d::ProcessGroup>& pg)
    : comm_state(std::make_shared<NcclEpCommState>(device, pg)) {}

NcclEpGroup::~NcclEpGroup() {
    comm_state->retired.store(true);
}

void NcclEpGroup::close() {
    close_group(*comm_state, /*drain_peers=*/true);
}

NcclEpHandle::~NcclEpHandle() {
    state->retired.store(true);
}

static std::shared_ptr<NcclEpProcessGroupState> get_pg_state(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg) {
    std::lock_guard<std::mutex> lock(pg_states_mutex);
    auto& states = pg_states();
    prune_expired_pg_states_locked(states);
    auto it = states.find(pg.get());
    if (it != states.end()) {
        return it->second;
    }
    return states.emplace(pg.get(), std::make_shared<NcclEpProcessGroupState>(pg)).first->second;
}

enum class GroupStatus : uint8_t { Live, Retired, Closed };

static void close_reclaimable_groups(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    c10::DeviceIndex device,
    std::vector<std::shared_ptr<NcclEpCommState>>& groups) {
    if (groups.empty()) {
        return;
    }
    auto options = at::TensorOptions().dtype(at::kByte);
    auto flags = at::empty({static_cast<int64_t>(groups.size())}, options);
    auto* status = flags.data_ptr<uint8_t>();
    for (size_t i = 0; i < groups.size(); ++i) {
        std::lock_guard<std::mutex> lock(groups[i]->mutex);
        status[i] = static_cast<uint8_t>(
            !groups[i]->native_group ? GroupStatus::Closed :
            groups[i]->retired.load() ? GroupStatus::Retired : GroupStatus::Live);
    }
    auto input = flags.to(c10::Device(at::kCUDA, device));
    auto output = at::empty({static_cast<int64_t>(groups.size()) * pg->getSize()}, input.options());
    ::c10d::AllgatherOptions opts;
    opts.asyncOp = false;
    // Keep internal EP votes out of ProcessGroup collective hooks.
    auto work = pg->hasBackendForDeviceType(at::kCUDA)
        ? pg->getBackend(at::kCUDA)->all_gather_single(output, input, opts)
        : pg->all_gather_single(output, input, opts);
    if (work) {
        work->wait();
    }
    auto votes = output.cpu();
    const auto* all_flags = votes.const_data_ptr<uint8_t>();
    std::vector<bool> destroy(groups.size(), false);
    std::vector<bool> forget(groups.size(), false);
    bool drain = false;
    for (size_t i = 0; i < groups.size(); ++i) {
        destroy[i] = true;
        forget[i] = true;
        for (int rank = 0; rank < pg->getSize(); ++rank) {
            auto value = static_cast<GroupStatus>(all_flags[rank * groups.size() + i]);
            destroy[i] = destroy[i] && value == GroupStatus::Retired;
            forget[i] = forget[i] && value == GroupStatus::Closed;
        }
        if (destroy[i]) {
            c10::cuda::CUDAGuard guard(groups[i]->device);
            C10_CUDA_CHECK(cudaDeviceSynchronize());
            drain = true;
        }
    }
    if (drain) {
        wait_for_ranks(pg, device);
    }
    for (size_t i = 0; i < groups.size(); ++i) {
        if (destroy[i]) {
            close_group(*groups[i]);
        }
    }
    size_t kept = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (!destroy[i] && !forget[i]) {
            if (kept != i) {
                groups[kept] = std::move(groups[i]);
            }
            ++kept;
        }
    }
    groups.resize(kept);
}

void nccl_ep_release_process_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    bool abort) {
    std::shared_ptr<NcclEpProcessGroupState> state;
    {
        std::lock_guard<std::mutex> lock(pg_states_mutex);
        auto& states = pg_states();
        auto it = states.find(pg.get());
        if (it == states.end()) {
            return;
        }
        if (it->second->owner.expired()) {
            if (!it->second->groups.empty()) {
                retired_pg_states().push_back(std::move(it->second));
            }
            states.erase(it);
            return;
        }
        state = it->second;
    }
    if (abort) {
        // No safe local native destroy API exists after a failed peer. Leave
        // the resources for process exit and never wait for a cleanup lock.
        state->status->store(ProcessGroupStatus::Aborted, std::memory_order_release);
        return;
    }
    auto open = ProcessGroupStatus::Open;
    state->status->compare_exchange_strong(open, ProcessGroupStatus::Closing);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->status->load(std::memory_order_acquire) != ProcessGroupStatus::Closing) {
        return;
    }
    std::optional<c10::DeviceIndex> drained_device;
    for (const auto& group : state->groups) {
        std::lock_guard<std::mutex> group_lock(group->mutex);
        if (group->native_group) {
            c10::cuda::CUDAGuard guard(group->device);
            C10_CUDA_CHECK(cudaDeviceSynchronize());
            drained_device = group->device;
        }
    }
    if (drained_device) {
        wait_for_ranks(pg, *drained_device);
    }
    for (const auto& group : state->groups) {
        close_group(*group);
    }
    auto closing = ProcessGroupStatus::Closing;
    if (state->status->compare_exchange_strong(closing, ProcessGroupStatus::Closed)) {
        if (state->abort_hook_id.has_value() && pg->hasBackendForDeviceType(at::kCUDA)) {
            auto cuda_backend = pg->getBackend(at::kCUDA);
            if (cuda_backend && cuda_backend->supportsAbortHooks()) {
                cuda_backend->unregisterAbortHook(*state->abort_hook_id);
            }
            state->abort_hook_id.reset();
        }
        state->groups.clear();
    }
}

c10::intrusive_ptr<NcclEpGroup> nccl_ep_create_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg,
    int64_t num_experts,
    int64_t max_dispatch_tokens_per_rank,
    int64_t max_recv_tokens_per_rank,
    int64_t max_token_bytes, NcclEpHtFlow ht_flow) {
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
    auto pg_state = get_pg_state(pg);
    std::lock_guard<std::mutex> lock(pg_state->mutex);
    TORCH_CHECK_VALUE(
        pg_state->status->load(std::memory_order_acquire) == ProcessGroupStatus::Open,
        "NCCL EP process group is closed");
    if (pg_state->groups.empty() && pg->hasBackendForDeviceType(at::kCUDA)) {
        const auto backend = pg->getBackend(at::kCUDA)->getBackendName();
        if (backend == "nccl" || backend == "nccl2" || backend == "nccl-lazy") {
            // A lazy communicator must be initialized and published before
            // lookup, including when this process group reuses a name.
            wait_for_ranks(pg, device_index);
        }
    }
    close_reclaimable_groups(pg, device_index, pg_state->groups);
    TORCH_CHECK_VALUE(
        pg_state->status->load(std::memory_order_acquire) == ProcessGroupStatus::Open,
        "NCCL EP process group is closed");
    const auto group_name = pg->getGroupName();
    auto comm_borrow = c10d::symmetric_memory::NCCLDevCommManager::get(
                           c10::Device(at::kCUDA, device_index))
                           .try_borrow_comm(group_name);
    TORCH_CHECK(
        comm_borrow.has_value(),
        "NCCL host communicator for group ",
        group_name,
        " not found. Have you rendezvoused any tensor with this group?");
    ncclComm_t comm = comm_borrow->comm();
    const auto num_local_experts = num_experts / world_size;
    const auto experts_per_lsa_team = ncclTeamLsa(comm).nRanks * num_local_experts;
    TORCH_CHECK_VALUE(
        experts_per_lsa_team % 4 == 0,
        "NCCL EP requires a multiple of four experts per local NCCL team, got ",
        experts_per_lsa_team);

    if (!pg_state->abort_hook_id.has_value() && pg->hasBackendForDeviceType(at::kCUDA)) {
        auto cuda_backend = pg->getBackend(at::kCUDA);
        if (cuda_backend && cuda_backend->supportsAbortHooks()) {
            const int64_t hook_id =
                next_abort_hook_id.fetch_add(1, std::memory_order_relaxed);
            std::weak_ptr<std::atomic<ProcessGroupStatus>> weak_status = pg_state->status;
            cuda_backend->registerAbortHook(hook_id, [weak_status]() {
                if (auto status = weak_status.lock()) {
                    status->store(ProcessGroupStatus::Aborted, std::memory_order_release);
                }
            });
            pg_state->abort_hook_id = hook_id;
        }
    }
    TORCH_CHECK_VALUE(
        pg_state->status->load(std::memory_order_acquire) == ProcessGroupStatus::Open,
        "NCCL EP process group is closed");

    pg_state->groups.reserve(pg_state->groups.size() + 1);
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
    auto result = c10::make_intrusive<NcclEpGroup>(device_index, pg);
    result->group_name = group_name;
    result->num_local_experts = num_local_experts;
    result->max_dispatch_tokens_per_rank = max_dispatch_tokens_per_rank;
    result->max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    result->max_token_bytes = max_token_bytes;
    result->comm_state->group_name = group_name;
    result->comm_state->native_comm = comm;
    result->comm_state->pg_status = pg_state->status;
    NCCL_EP_CHECK(ncclEpCreateGroup(&result->comm_state->native_group, comm, &config));
    pg_state->groups.push_back(result->comm_state);
    return result;
}

c10::intrusive_ptr<NcclEpHandle> nccl_ep_create_handle(
    const c10::intrusive_ptr<NcclEpGroup>& group,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter,
    NcclEpLayout layout, int64_t alignment) {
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
        alignment > 0 && (alignment & (alignment - 1)) == 0,
        "expert alignment must be a positive power of two");
    TORCH_CHECK_VALUE(layout == NcclEpLayout::ExpertMajor || alignment == 1,
        "expert alignment is only supported for expert_major routing");
    // Release the operation lock before handle cleanup on an exception.
    c10::intrusive_ptr<NcclEpHandle> handle;
    NcclEpOperation operation(group);
    operation.check_device(topk_idx);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto& state = *group->comm_state;
    for (size_t i = 0; i < state.handles.size();) {
        if (!state.handles[i]->retired.load()) {
            ++i;
            continue;
        }
        destroy_handle(*state.handles[i]);
        state.handles[i] = std::move(state.handles.back());
        state.handles.pop_back();
    }
    state.handles.reserve(state.handles.size() + 1);

    auto recv_total_counter = at::empty(
        {1}, topk_idx.options().dtype(at::kInt));

    // HT FLAT needs a live int32 counter to use the pec scan kernel; mixing
    // pec then nopec on a reused group has hit illegal-address in the nopec JIT.
    // Expert-major uses the library's internal counter; rank-major is LL-only.
    at::Tensor expert_counter;
    if (recv_expert_counter.has_value()) {
      expert_counter = *recv_expert_counter;
      TORCH_CHECK(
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
      operation.check_device(expert_counter);
    } else if (layout == NcclEpLayout::Flat) {
      TORCH_CHECK(
          group->num_local_experts > 0,
          "nccl_ep_create_handle: group has no local experts");
      expert_counter = at::zeros(
          {group->num_local_experts}, topk_idx.options().dtype(at::kInt));
    }

    EpTensor topk(topk_idx.to(at::kLong));
    std::optional<EpTensor> total;
    if (recv_total_counter.defined()) total.emplace(recv_total_counter);

    ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    layout_info.recv_total_counter = total ? &total->desc : nullptr;

    std::optional<EpTensor> counter;
    if (expert_counter.defined()) {
        counter.emplace(expert_counter);
        layout_info.expert_counters = &counter->desc;
    }

    ncclEpHandleConfig_t handle_config = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_config.dispatch_output_per_expert_alignment = static_cast<size_t>(alignment);
    auto resources = std::make_shared<NcclEpHandleState>();
    handle = c10::make_intrusive<NcclEpHandle>(group, resources, layout, group->group_name);
    resources->topk_idx = std::move(topk.t);
    resources->recv_total_counter = std::move(recv_total_counter);
    resources->recv_expert_counter = std::move(expert_counter);
    NCCL_EP_CHECK(ncclEpCreateHandle(
        &resources->native_handle, state.native_group,
        to_nccl_layout(layout),
        &topk.desc,
        &layout_info,
        &handle_config,
        stream));
    state.handles.push_back(resources);
    return handle;
}

void nccl_ep_update_handle(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& topk_idx,
    const std::optional<at::Tensor>& recv_expert_counter) {
    TORCH_CHECK_TYPE(
        topk_idx.scalar_type() == at::kInt || topk_idx.scalar_type() == at::kLong,
        "topk_idx must have dtype int32 or int64, got ",
        topk_idx.scalar_type());
    NcclEpOperation operation(handle->group);
    TORCH_CHECK_VALUE(
        topk_idx.sizes() == handle->state->topk_idx.sizes(),
        "Routing updates must preserve the original top-k shape");
    TORCH_CHECK_VALUE(
        topk_idx.device() == handle->state->topk_idx.device(),
        "Routing updates must preserve the original device");
    TORCH_CHECK_VALUE(
        handle->layout != NcclEpLayout::ExpertMajor || recv_expert_counter.has_value(),
        "expert_major routing updates require per-expert token counts");
    operation.check_device(topk_idx);
    if (handle->state->recv_total_counter.defined()) operation.check_device(handle->state->recv_total_counter);
    at::Tensor expert_counter = recv_expert_counter.value_or(handle->state->recv_expert_counter);
    if (expert_counter.defined()) {
        TORCH_CHECK_VALUE(
            expert_counter.dim() == 1 && expert_counter.scalar_type() == at::kInt &&
                expert_counter.device() == topk_idx.device() &&
                expert_counter.numel() == handle->group->num_local_experts,
            "recv_expert_counter must be a 1D int32 tensor with one entry per local expert");
        operation.check_device(expert_counter);
    }
    EpTensor topk(topk_idx.to(at::kLong));
    std::optional<EpTensor> total;
    if (handle->state->recv_total_counter.defined()) total.emplace(handle->state->recv_total_counter);
    std::optional<EpTensor> counter;
    if (expert_counter.defined()) counter.emplace(expert_counter);
    ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    layout_info.recv_total_counter = total ? &total->desc : nullptr;
    layout_info.expert_counters = counter ? &counter->desc : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    NCCL_EP_CHECK(ncclEpUpdateHandle(
        handle->state->native_handle,
        &topk.desc,
        &layout_info,
        stream));
    handle->state->topk_idx = std::move(topk.t);
    handle->state->recv_expert_counter = std::move(expert_counter);
}

int64_t nccl_ep_handle_get_num_recv_tokens(
    const c10::intrusive_ptr<NcclEpHandle>& handle) {
    at::Tensor recv_total_counter;
    {
        NcclEpOperation operation(handle->group);
        TORCH_CHECK(
            handle->state->recv_total_counter.defined(),
            "nccl_ep_handle_get_num_recv_tokens: handle has no recv_total_counter");
        recv_total_counter = handle->state->recv_total_counter;
    }
    return recv_total_counter.item<int32_t>();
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
            hidden_size <= std::numeric_limits<int64_t>::max() - scale_bytes,
            name, " rows exceed max_token_bytes (", max_bytes, ")");
        row_bytes = hidden_size + scale_bytes;
    } else {
        const int64_t elem_size = static_cast<int64_t>(tokens.element_size());
        TORCH_CHECK_VALUE(
            hidden_size <= std::numeric_limits<int64_t>::max() / elem_size,
            name, " rows exceed max_token_bytes (", max_bytes, ")");
        row_bytes = hidden_size * elem_size;
    }
    TORCH_CHECK_VALUE(
        row_bytes <= max_bytes,
        name, " rows are ", row_bytes, " bytes, above max_token_bytes (",
        max_bytes, ")");
    return row_bytes;
}

static void check_weights(
    const at::Tensor& weights, int64_t top_k, bool expert_major, const char* name) {
    TORCH_CHECK_VALUE(
        weights.scalar_type() == at::kFloat &&
            (expert_major ? weights.dim() == 1
                          : weights.dim() == 2 && weights.size(1) == top_k),
        name, " must be float32 ", expert_major ? "[slots]" : "[slots, top_k]",
        " with top_k=", top_k, ", got ", weights.scalar_type(), " ", weights.sizes());
}

static int64_t check_dispatch_shapes(
    const NcclEpHandle& handle,
    const at::Tensor& tokens,
    const std::optional<at::Tensor>& topk_weights,
    const at::Tensor& out_tokens,
    const std::optional<at::Tensor>& out_topk_weights,
    const std::optional<at::Tensor>& out_topk_idx) {
    const auto& topk = handle.state->topk_idx;
    const int64_t capacity = handle.group->max_recv_tokens_per_rank;
    const auto row_bytes = check_rows(handle, tokens, "tokens");
    TORCH_CHECK_VALUE(
        row_bytes > 0 && row_bytes % 16 == 0,
        "NCCL EP dispatch token rows must be a positive multiple of 16 bytes, got ",
        row_bytes);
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
            out_tokens.element_size() == tokens.element_size(),
        "out_tokens must have at least ", capacity,
        " rows (max_recv_tokens_per_rank) and match the token row width and "
        "element size, got ", out_tokens.scalar_type(), " ", out_tokens.sizes());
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
    const auto& topk = handle.state->topk_idx;
    const auto row_bytes = check_rows(handle, expert_tokens, "expert_tokens", mxfp8);
    TORCH_CHECK_VALUE(
        row_bytes > 0 && row_bytes % 16 == 0,
        "NCCL EP combine token rows must be a positive multiple of 16 bytes, got ",
        row_bytes);
    TORCH_CHECK_VALUE(
        out_tokens.dim() == 2 && out_tokens.size(0) == topk.size(0) &&
            out_tokens.size(1) == expert_tokens.size(1) &&
            out_tokens.element_size() == expert_tokens.element_size(),
        "combine output must be [", topk.size(0), ", ", expert_tokens.size(1),
        "] with the expert token element size, got ", out_tokens.scalar_type(),
        " ", out_tokens.sizes());
    if (topk_weights) {
        check_weights(
            *topk_weights, topk.size(1),
            handle.layout == NcclEpLayout::ExpertMajor, "topk_weights");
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
    NcclEpOperation operation(handle->group);
    const int64_t token_row_bytes = check_dispatch_shapes(
        *handle, tokens, topk_weights, out_tokens, out_topk_weights, out_topk_idx);
    if (scales) {
        TORCH_CHECK_VALUE(
            scales->dim() == 2 && scales->size(0) == tokens.size(0) &&
                out_scales->dim() == 2 &&
                out_scales->size(0) >= out_tokens.size(0) &&
                out_scales->size(1) == scales->size(1) &&
                out_scales->element_size() == scales->element_size(),
            "scales must be [num_tokens, n] and out_scales [>= out_tokens rows, n] "
            "with the same element size, got ", scales->sizes(), " and ",
            out_scales->sizes());
        const int64_t scale_elem_size = static_cast<int64_t>(scales->element_size());
        const int64_t max_bytes = handle->group->max_token_bytes;
        TORCH_CHECK_VALUE(
            scales->size(1) <= std::numeric_limits<int64_t>::max() / scale_elem_size,
            "scale rows exceed max_token_bytes (", max_bytes, ")");
        const int64_t scale_row_bytes = scales->size(1) * scale_elem_size;
        TORCH_CHECK_VALUE(
            scale_row_bytes > 0 && scale_row_bytes % 16 == 0,
            "NCCL EP dispatch scale rows must be a positive multiple of 16 bytes, got ",
            scale_row_bytes);
        TORCH_CHECK_VALUE(
            token_row_bytes <= max_bytes &&
                scale_row_bytes <= max_bytes - token_row_bytes,
            "quantized dispatch rows are ",
            token_row_bytes, " + ", scale_row_bytes,
            " bytes, above max_token_bytes (", max_bytes, ")");
        for (const at::Tensor* value : {&*scales, &*out_scales}) {
            TORCH_CHECK_VALUE(
                reinterpret_cast<uintptr_t>(value->data_ptr()) % 16 == 0,
                "MXFP8 scale storage must be 16-byte aligned");
        }
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    auto ep_handle = handle->state->native_handle;

    // topk_idx is bound to the handle at nccl_ep_create_handle time; the new
    // ncclEpDispatch API doesn't take it as a per-call input.
    operation.check_device(tokens);
    operation.check_device(out_tokens);
    if (topk_weights) operation.check_device(*topk_weights);
    if (out_topk_weights) operation.check_device(*out_topk_weights);
    if (out_topk_idx) operation.check_device(*out_topk_idx);
    std::optional<EpTensor> in_scales, out_scales_desc;
    if (scales) {
        operation.check_device(*scales);
        operation.check_device(*out_scales);
        in_scales.emplace(make_ep_tensor(*scales, handle->group_name));
        out_scales_desc.emplace(make_ep_tensor(*out_scales, handle->group_name));
    }
    EpTensor in_tokens = make_ep_tensor(tokens, handle->group_name);
    std::optional<EpTensor> in_weights;
    if (topk_weights) in_weights.emplace(*topk_weights);
    // Output may also be symm_mem-backed (zero-copy RDMA write path).
    EpTensor out_tok = make_ep_tensor(out_tokens, handle->group_name);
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
    NcclEpOperation operation(handle->group);
    check_combine_shapes(
        *handle, expert_tokens, out_tokens, topk_weights, out_topk_weights,
        quant_recipe == NCCL_EP_COMB_QUANT_MXFP8);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto ep_handle = handle->state->native_handle;

    operation.check_device(expert_tokens);
    operation.check_device(out_tokens);
    if (topk_weights) operation.check_device(*topk_weights);
    if (out_topk_weights) operation.check_device(*out_topk_weights);
    EpTensor in_tok = make_ep_tensor(expert_tokens, handle->group_name);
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

void nccl_ep_set_pre_destroy_hook_for_testing(std::function<void()> hook) {
    auto next = hook
        ? std::make_shared<std::function<void()>>(std::move(hook))
        : nullptr;
    std::shared_ptr<std::function<void()>> prev;
    {
        std::lock_guard<std::mutex> lock(pre_destroy_hook_mutex);
        prev = std::exchange(pre_destroy_hook, std::move(next));
        has_pre_destroy_hook.store(
            static_cast<bool>(pre_destroy_hook), std::memory_order_release);
    }
}

NcclEpCommBorrowForTesting::~NcclEpCommBorrowForTesting() = default;

void NcclEpCommBorrowForTesting::release() {
    if (state) {
        state->guard.release();
    }
}

std::shared_ptr<NcclEpCommBorrowForTesting> nccl_ep_borrow_comm_for_testing(
    const c10::intrusive_ptr<::c10d::ProcessGroup>& pg) {
    auto device = c10::Device(at::kCUDA, at::cuda::current_device());
    auto guard = c10d::symmetric_memory::NCCLDevCommManager::get(device)
                     .try_borrow_comm(pg->getGroupName());
    if (!guard.has_value()) {
        return nullptr;
    }
    auto state = std::make_shared<NcclEpCommBorrowForTestingState>();
    state->guard = std::move(*guard);
    return std::make_shared<NcclEpCommBorrowForTesting>(std::move(state));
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
    const at::Tensor& tokens,
    const at::Tensor& scales,
    at::Tensor& out_tokens,
    at::Tensor& out_scales) {
    nccl_ep_dispatch_impl(handle, tokens, std::nullopt, out_tokens,
        std::nullopt, std::nullopt, true,
        scales, out_scales, NCCL_EP_DISP_QUANT_FWD);
}

void nccl_ep_combine_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    at::Tensor& out_tokens) {
    nccl_ep_combine_impl(handle, tokens, out_tokens, std::nullopt,
        std::nullopt, false, NCCL_EP_COMB_QUANT_MXFP8);
}

void nccl_ep_combine_backward_quantized(
    const c10::intrusive_ptr<NcclEpHandle>& handle,
    const at::Tensor& tokens,
    const at::Tensor& topk_weights,
    at::Tensor& out_tokens,
    at::Tensor& out_topk_weights) {
    nccl_ep_combine_impl(handle, tokens, out_tokens, topk_weights,
        out_topk_weights, true, NCCL_EP_COMB_QUANT_MXFP8);
}

} // namespace c10d::nccl_ep

#else // USE_NCCL_EP

namespace c10d::nccl_ep {

struct NcclEpCommBorrowForTestingState {};

NcclEpGroup::NcclEpGroup(
    c10::DeviceIndex, const c10::intrusive_ptr<::c10d::ProcessGroup>&) {}
NcclEpGroup::~NcclEpGroup() = default;
NcclEpHandle::~NcclEpHandle() = default;

[[noreturn]] static void not_supported() {
    TORCH_CHECK(false, "PyTorch was not built with USE_NCCL_EP=1");
}

void NcclEpGroup::close() {
    not_supported();
}

void nccl_ep_release_process_group(
    const c10::intrusive_ptr<::c10d::ProcessGroup>&,
    bool) {
    not_supported();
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
    NcclEpLayout, int64_t) {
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

NcclEpCommBorrowForTesting::~NcclEpCommBorrowForTesting() = default;

void NcclEpCommBorrowForTesting::release() {
    not_supported();
}

void nccl_ep_set_pre_destroy_hook_for_testing(std::function<void()>) {
    not_supported();
}

std::shared_ptr<NcclEpCommBorrowForTesting> nccl_ep_borrow_comm_for_testing(
    const c10::intrusive_ptr<::c10d::ProcessGroup>&) {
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
