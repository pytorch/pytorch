#pragma once

#include <c10/util/Exception.h>
#include <nccl.h>
#include <nccl_device.h>

#include <string>
#include <vector>

// ncclGin::get, used by the network path of the all-to-all kernels, landed in
// NCCL 2.30.3.
#if NCCL_VERSION_CODE < NCCL_VERSION(2, 30, 3)
#error "USE_NVSHMEM_NCCL requires NCCL >= 2.30.3"
#endif

#define NVSHMEM_NCCL_CHECK(cmd, msg)                                       \
  do {                                                                     \
    ncclResult_t _res = (cmd);                                             \
    TORCH_CHECK(_res == ncclSuccess, msg, ": ", ncclGetErrorString(_res)); \
  } while (0)

namespace c10d::nvshmem_extension {

// Device barriers that may be in flight at once on one comm. A kernel CTA
// that synchronizes with its peers uses the barrier slot of its block index.
constexpr int kMaxBarrierSlots = 32;

// The NCCL resources behind the NVSHMEM backend for one group membership: a
// host comm bootstrapped through the group's store, so it does not depend on
// the group's c10d backend, and the device comm that kernels take by value.
struct NCCLGroupComm {
  ncclComm_t comm{nullptr};
  ncclDevComm devcomm{};
  int rank{-1};
  int world_size{0};
  // Rank r of the comm is global rank r, for every global rank.
  bool spans_world{false};
};

// Returns the comm for `global_ranks` (the group's rank -> global rank map) on
// `device_idx`, creating it through `group_name`'s store on first use. The
// first call for a membership is collective over the group. Groups with the
// same membership share one comm, which lives until the process exits:
// windows registered on it stay valid for as long as their allocations do.
NCCLGroupComm& get_group_comm(
    const std::string& group_name,
    const std::vector<int>& global_ranks,
    int device_idx);

} // namespace c10d::nvshmem_extension
