#pragma once

#include <cstdint>

#include <torch/csrc/distributed/ibverbs/IbVerbsAbi.h>

// Binary layouts of the libmlx5 objects that the mlx5 provider code uses. They
// match the public rdma-core header <infiniband/mlx5dv.h>, which keeps these
// layouts stable. See IbVerbsAbi.h.

namespace torch::distributed::ibverbs::mlx5::abi {

using ibverbs::abi::ibv_cq;
using ibverbs::abi::ibv_device;
using ibverbs::abi::ibv_qp;

struct mlx5dv_qp {
  uint32_t* dbrec;
  struct {
    void* buf;
    uint32_t wqe_cnt;
    uint32_t stride;
  } sq;
  struct {
    void* buf;
    uint32_t wqe_cnt;
    uint32_t stride;
  } rq;
  struct {
    void* reg;
    uint32_t size;
  } bf;
  uint64_t comp_mask;
  int64_t uar_mmap_offset;
  uint32_t tirn;
  uint32_t tisn;
  uint32_t rqn;
  uint32_t sqn;
  uint64_t tir_icm_addr;
};

struct mlx5dv_cq {
  void* buf;
  uint32_t* dbrec;
  uint32_t cqe_cnt;
  uint32_t cqe_size;
  void* cq_uar;
  uint32_t cqn;
  uint64_t comp_mask;
};

// libmlx5 reads only the members named by the object type mask.
struct mlx5dv_obj {
  struct {
    ibv_qp* in;
    mlx5dv_qp* out;
  } qp;
  struct {
    ibv_cq* in;
    mlx5dv_cq* out;
  } cq;
  struct {
    void* in;
    void* out;
  } other[6];
};

constexpr uint64_t MLX5DV_OBJ_QP = 1 << 0;
constexpr uint64_t MLX5DV_OBJ_CQ = 1 << 1;

constexpr int MLX5_RCV_DBR = 0;
constexpr int MLX5_SND_DBR = 1;

#if defined(__LP64__)
static_assert(sizeof(mlx5dv_qp) == 96);
static_assert(sizeof(mlx5dv_cq) == 48);
static_assert(sizeof(mlx5dv_obj) == 128);
#endif

} // namespace torch::distributed::ibverbs::mlx5::abi
