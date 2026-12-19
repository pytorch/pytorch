#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NCCLGroupComm.hpp>

#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/ShmemDeviceState.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>

namespace c10d::nvshmem_extension {

namespace {

ncclDevCommRequirements devcomm_requirements(ncclComm_t comm) {
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NVSHMEM_NCCL_CHECK(
      ncclCommQueryProperties(comm, &props), "ncclCommQueryProperties failed");
  TORCH_CHECK(
      props.deviceApiSupport,
      "The NVSHMEM backend needs NCCL device API support, which this NCCL "
      "communicator lacks");
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = kMaxBarrierSlots;
  // Peers outside the LSA (NVLink) domain are reached over GIN.
  if (props.nLsaTeams > 1 && props.ginType != NCCL_GIN_TYPE_NONE) {
    reqs.ginForceEnable = true;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    reqs.barrierCount = kMaxBarrierSlots;
    reqs.worldGinBarrierCount = kMaxBarrierSlots;
    reqs.ginSignalCount = kMaxBarrierSlots;
  }
  return reqs;
}

} // namespace

NCCLGroupComm& get_group_comm(
    const std::string& group_name,
    const std::vector<int>& global_ranks,
    int device_idx) {
  // Keyed by (device, rank -> global rank map).
  using Key = std::pair<int, std::vector<int>>;
  static std::mutex mutex;
  static std::map<Key, std::unique_ptr<NCCLGroupComm>> comms;
  static symmetric_memory::StoreExchange store_exchange("NVSHMEMNCCLGroupComm");

  std::lock_guard<std::mutex> lock(mutex);
  auto& entry = comms[{device_idx, global_ranks}];
  if (entry) {
    return *entry;
  }

  auto group = resolve_process_group(group_name);
  auto gc = std::make_unique<NCCLGroupComm>();
  gc->rank = group->getRank();
  gc->world_size = group->getSize();
  TORCH_CHECK(
      static_cast<size_t>(gc->world_size) == global_ranks.size(),
      "group ",
      group_name,
      " has ",
      gc->world_size,
      " ranks but its rank map has ",
      global_ranks.size());

  c10::cuda::CUDAGuard guard(device_idx);
  ncclUniqueId id{};
  if (gc->rank == 0) {
    NVSHMEM_NCCL_CHECK(ncclGetUniqueId(&id), "ncclGetUniqueId failed");
  }
  auto ids = store_exchange.all_gather(
      group->getStore(), gc->rank, gc->world_size, id);
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  NVSHMEM_NCCL_CHECK(
      ncclCommInitRankConfig(
          &gc->comm, gc->world_size, ids[0], gc->rank, &config),
      "ncclCommInitRankConfig failed for group " + group_name);
  auto reqs = devcomm_requirements(gc->comm);
  NVSHMEM_NCCL_CHECK(
      ncclDevCommCreate(gc->comm, &reqs, &gc->devcomm),
      "ncclDevCommCreate failed for group " + group_name);
  std::vector<int> world(resolve_process_group("0")->getSize());
  std::iota(world.begin(), world.end(), 0);
  gc->spans_world = global_ranks == world;
  if (gc->spans_world) {
    ShmemDeviceContext::get(device_idx).set_world_comm(*gc);
  }
  entry = std::move(gc);
  return *entry;
}

} // namespace c10d::nvshmem_extension
