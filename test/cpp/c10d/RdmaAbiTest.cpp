// Compares the vendored layouts in torch/csrc/distributed/rdma with the
// rdma-core headers, if the build host has them.
#include <gtest/gtest.h>

#include <torch/csrc/distributed/rdma/VerbsAbi.h>
#include <torch/csrc/distributed/rdma/mlx5/Mlx5Abi.h>

#if __has_include(<infiniband/verbs.h>) && __has_include(<infiniband/mlx5dv.h>)
#define HAS_RDMA_CORE_HEADERS
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>

#include <cstddef>

namespace a = torch::distributed::rdma::abi;
namespace m = torch::distributed::rdma::mlx5::abi;

#define SAME_SIZE(T) static_assert(sizeof(a::T) == sizeof(::T), #T " size")
#define SAME_OFF(T, F) \
  static_assert(offsetof(a::T, F) == offsetof(::T, F), #T "." #F)
#define SAME_MLX5_SIZE(T) static_assert(sizeof(m::T) == sizeof(::T), #T " size")
#define SAME_MLX5_OFF(T, F) \
  static_assert(offsetof(m::T, F) == offsetof(::T, F), #T "." #F)

SAME_SIZE(ibv_device_attr);
SAME_OFF(ibv_device_attr, node_guid);
SAME_OFF(ibv_device_attr, max_mr_size);
SAME_OFF(ibv_device_attr, vendor_part_id);
SAME_OFF(ibv_device_attr, max_qp_rd_atom);
SAME_OFF(ibv_device_attr, max_qp_init_rd_atom);
SAME_OFF(ibv_device_attr, atomic_cap);
SAME_OFF(ibv_device_attr, phys_port_cnt);
SAME_SIZE(ibv_port_attr);
SAME_OFF(ibv_port_attr, active_mtu);
SAME_OFF(ibv_port_attr, gid_tbl_len);
SAME_OFF(ibv_port_attr, lid);
SAME_OFF(ibv_port_attr, link_layer);
SAME_OFF(ibv_port_attr, active_speed_ex);
SAME_SIZE(ibv_wc);
SAME_OFF(ibv_wc, status);
SAME_OFF(ibv_wc, opcode);
SAME_OFF(ibv_wc, byte_len);
SAME_OFF(ibv_wc, imm_data);
SAME_OFF(ibv_wc, qp_num);
SAME_OFF(ibv_wc, wc_flags);
SAME_OFF(ibv_mr, addr);
SAME_OFF(ibv_mr, length);
SAME_OFF(ibv_mr, lkey);
SAME_OFF(ibv_mr, rkey);
SAME_SIZE(ibv_global_route);
SAME_SIZE(ibv_ah_attr);
SAME_OFF(ibv_ah_attr, dlid);
SAME_OFF(ibv_ah_attr, is_global);
SAME_OFF(ibv_ah_attr, port_num);
SAME_SIZE(ibv_qp_cap);
SAME_SIZE(ibv_qp_init_attr);
SAME_OFF(ibv_qp_init_attr, send_cq);
SAME_OFF(ibv_qp_init_attr, cap);
SAME_OFF(ibv_qp_init_attr, qp_type);
SAME_SIZE(ibv_qp_attr);
SAME_OFF(ibv_qp_attr, path_mtu);
SAME_OFF(ibv_qp_attr, dest_qp_num);
SAME_OFF(ibv_qp_attr, qp_access_flags);
SAME_OFF(ibv_qp_attr, ah_attr);
SAME_OFF(ibv_qp_attr, pkey_index);
SAME_OFF(ibv_qp_attr, max_rd_atomic);
SAME_OFF(ibv_qp_attr, max_dest_rd_atomic);
SAME_OFF(ibv_qp_attr, min_rnr_timer);
SAME_OFF(ibv_qp_attr, port_num);
SAME_OFF(ibv_qp_attr, timeout);
SAME_OFF(ibv_qp_attr, rnr_retry);
SAME_OFF(ibv_qp_attr, rate_limit);
SAME_SIZE(ibv_sge);
SAME_SIZE(ibv_send_wr);
SAME_OFF(ibv_send_wr, sg_list);
SAME_OFF(ibv_send_wr, opcode);
SAME_OFF(ibv_send_wr, send_flags);
SAME_OFF(ibv_send_wr, imm_data);
SAME_OFF(ibv_send_wr, wr);
SAME_OFF(ibv_send_wr, wr.atomic.compare_add);
SAME_OFF(ibv_send_wr, wr.atomic.rkey);
SAME_OFF(ibv_send_wr, wr.rdma.rkey);
SAME_SIZE(ibv_recv_wr);
SAME_OFF(ibv_qp, context);
SAME_OFF(ibv_qp, qp_num);
SAME_OFF(ibv_qp, qp_type);
SAME_OFF(ibv_cq, cqe);
SAME_SIZE(ibv_context_ops);
SAME_OFF(ibv_context_ops, poll_cq);
SAME_OFF(ibv_context_ops, post_send);
SAME_OFF(ibv_context_ops, post_recv);
SAME_OFF(ibv_context, device);
SAME_OFF(ibv_context, ops);
SAME_OFF(ibv_context, num_comp_vectors);
SAME_MLX5_SIZE(mlx5dv_qp);
SAME_MLX5_OFF(mlx5dv_qp, sq);
SAME_MLX5_OFF(mlx5dv_qp, rq);
SAME_MLX5_OFF(mlx5dv_qp, bf);
SAME_MLX5_OFF(mlx5dv_qp, comp_mask);
SAME_MLX5_SIZE(mlx5dv_cq);
SAME_MLX5_OFF(mlx5dv_cq, cqe_cnt);
SAME_MLX5_OFF(mlx5dv_cq, cqn);
SAME_MLX5_SIZE(mlx5dv_obj);
SAME_MLX5_OFF(mlx5dv_obj, cq);

static_assert(a::IBV_QPT_RC == IBV_QPT_RC);
static_assert(a::IBV_QPS_RTS == IBV_QPS_RTS);
static_assert(a::IBV_QP_DEST_QPN == IBV_QP_DEST_QPN);
static_assert(a::IBV_QP_MAX_DEST_RD_ATOMIC == IBV_QP_MAX_DEST_RD_ATOMIC);
static_assert(a::IBV_WR_ATOMIC_FETCH_AND_ADD == IBV_WR_ATOMIC_FETCH_AND_ADD);
static_assert(a::IBV_WR_RDMA_READ == IBV_WR_RDMA_READ);
static_assert(a::IBV_SEND_SIGNALED == IBV_SEND_SIGNALED);
static_assert(a::IBV_ACCESS_RELAXED_ORDERING == IBV_ACCESS_RELAXED_ORDERING);
static_assert(m::MLX5DV_OBJ_QP == MLX5DV_OBJ_QP);
static_assert(m::MLX5DV_OBJ_CQ == MLX5DV_OBJ_CQ);
static_assert(m::MLX5_SND_DBR == MLX5_SND_DBR);
static_assert(m::MLX5_RCV_DBR == MLX5_RCV_DBR);
#endif

TEST(RdmaAbiTest, LayoutsMatchRdmaCoreHeaders) {
#ifndef HAS_RDMA_CORE_HEADERS
  GTEST_SKIP() << "the build host has no rdma-core headers";
#endif
}
