#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NCCLGroupComm.hpp>

namespace c10d::nvshmem_extension {

bool is_nvshmem_available() {
  int version = 0;
  return ncclGetVersion(&version) == ncclSuccess &&
      version >= NCCL_VERSION(2, 30, 3);
}

// libnvshmem's values, which the Triton device functions also take.
ShmemOps shmem_ops() {
  return {
      static_cast<ShmemSignalOp>(9),
      static_cast<ShmemSignalOp>(10),
      static_cast<ShmemCompareOp>(0),
      static_cast<ShmemCompareOp>(1),
      static_cast<ShmemCompareOp>(2),
      static_cast<ShmemCompareOp>(5),
      static_cast<ShmemCompareOp>(4),
      static_cast<ShmemCompareOp>(3)};
}

void nvshmemx_cumodule_init(uintptr_t module) {
  TORCH_CHECK(
      false,
      "Triton NVSHMEM kernels are not supported yet by the NCCL-based "
      "NVSHMEM backend");
}

// Comms are keyed by membership and outlive their groups, so there is nothing
// to release per group.
void release_nvshmem_team_pool(const std::string& group_name) {}

} // namespace c10d::nvshmem_extension
