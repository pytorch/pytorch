// Compares the vendored layouts in torch/csrc/distributed/ibverbs with the
// rdma-core headers, if the build host has them.
#include <gtest/gtest.h>

#include <torch/csrc/distributed/ibverbs/IbVerbsAbi.h>
#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5Abi.h>

#if __has_include(<infiniband/verbs.h>) && __has_include(<infiniband/mlx5dv.h>)
#define HAS_RDMA_CORE_HEADERS
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>

#include <cstddef>

namespace a = torch::distributed::ibverbs::abi;
namespace m = torch::distributed::ibverbs::mlx5::abi;

#define SAME_SIZE(T) static_assert(sizeof(a::T) == sizeof(::T), #T " size")
#define SAME_OFF(T, F) \
  static_assert(offsetof(a::T, F) == offsetof(::T, F), #T "." #F)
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
// ibv_port_attr grows across rdma-core versions (e.g. active_speed_ex in v41);
// IbVerbs.cpp calls ibv_query_port@IBVERBS_1.1, which writes only the legacy
// prefix up to link_layer/flags.
static_assert(
    sizeof(a::ibv_port_attr) >=
        offsetof(::ibv_port_attr, flags) + sizeof(::ibv_port_attr::flags),
    "ibv_port_attr prefix size");
SAME_OFF(ibv_port_attr, state);
SAME_OFF(ibv_port_attr, max_mtu);
SAME_OFF(ibv_port_attr, active_mtu);
SAME_OFF(ibv_port_attr, gid_tbl_len);
SAME_OFF(ibv_port_attr, lid);
SAME_OFF(ibv_port_attr, active_width);
SAME_OFF(ibv_port_attr, active_speed);
SAME_OFF(ibv_port_attr, phys_state);
SAME_OFF(ibv_port_attr, link_layer);
SAME_OFF(ibv_port_attr, flags);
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
// mlx5dv_qp, mlx5dv_cq, and mlx5dv_obj append new fields across rdma-core
// versions (e.g. mlx5dv_obj::devx after v39); Mlx5.cpp leaves comp_mask=0 and
// only passes MLX5DV_OBJ_QP / MLX5DV_OBJ_CQ.
static_assert(
    sizeof(m::mlx5dv_qp) >=
        offsetof(::mlx5dv_qp, comp_mask) + sizeof(::mlx5dv_qp::comp_mask),
    "mlx5dv_qp prefix size");
SAME_MLX5_OFF(mlx5dv_qp, sq);
SAME_MLX5_OFF(mlx5dv_qp, sq.wqe_cnt);
SAME_MLX5_OFF(mlx5dv_qp, sq.stride);
SAME_MLX5_OFF(mlx5dv_qp, rq);
SAME_MLX5_OFF(mlx5dv_qp, rq.wqe_cnt);
SAME_MLX5_OFF(mlx5dv_qp, rq.stride);
SAME_MLX5_OFF(mlx5dv_qp, bf);
SAME_MLX5_OFF(mlx5dv_qp, bf.reg);
SAME_MLX5_OFF(mlx5dv_qp, bf.size);
SAME_MLX5_OFF(mlx5dv_qp, dbrec);
SAME_MLX5_OFF(mlx5dv_qp, comp_mask);
static_assert(
    sizeof(m::mlx5dv_cq) >=
        offsetof(::mlx5dv_cq, comp_mask) + sizeof(::mlx5dv_cq::comp_mask),
    "mlx5dv_cq prefix size");
SAME_MLX5_OFF(mlx5dv_cq, buf);
SAME_MLX5_OFF(mlx5dv_cq, dbrec);
SAME_MLX5_OFF(mlx5dv_cq, cqe_cnt);
SAME_MLX5_OFF(mlx5dv_cq, cqe_size);
SAME_MLX5_OFF(mlx5dv_cq, cq_uar);
SAME_MLX5_OFF(mlx5dv_cq, cqn);
SAME_MLX5_OFF(mlx5dv_cq, comp_mask);
static_assert(
    sizeof(m::mlx5dv_obj) >=
        offsetof(::mlx5dv_obj, cq) + sizeof(::mlx5dv_obj::cq),
    "mlx5dv_obj prefix size");
SAME_MLX5_OFF(mlx5dv_obj, qp);
SAME_MLX5_OFF(mlx5dv_obj, cq);
static_assert(
    sizeof(m::mlx5dv_obj::qp) == sizeof(::mlx5dv_obj::qp),
    "mlx5dv_obj.qp size");
static_assert(
    sizeof(m::mlx5dv_obj::cq) == sizeof(::mlx5dv_obj::cq),
    "mlx5dv_obj.cq size");

static_assert(a::IBV_QPT_RC == IBV_QPT_RC);
static_assert(static_cast<int>(a::IBV_QPS_RESET) == IBV_QPS_RESET);
static_assert(static_cast<int>(a::IBV_QPS_INIT) == IBV_QPS_INIT);
static_assert(static_cast<int>(a::IBV_QPS_RTR) == IBV_QPS_RTR);
static_assert(static_cast<int>(a::IBV_QPS_RTS) == IBV_QPS_RTS);
static_assert(static_cast<int>(a::IBV_QPS_SQD) == IBV_QPS_SQD);
static_assert(static_cast<int>(a::IBV_QPS_SQE) == IBV_QPS_SQE);
static_assert(static_cast<int>(a::IBV_QPS_ERR) == IBV_QPS_ERR);
static_assert(static_cast<int>(a::IBV_MTU_256) == IBV_MTU_256);
static_assert(static_cast<int>(a::IBV_MTU_512) == IBV_MTU_512);
static_assert(static_cast<int>(a::IBV_MTU_1024) == IBV_MTU_1024);
static_assert(static_cast<int>(a::IBV_MTU_2048) == IBV_MTU_2048);
static_assert(static_cast<int>(a::IBV_MTU_4096) == IBV_MTU_4096);
static_assert(static_cast<int>(a::IBV_PORT_NOP) == IBV_PORT_NOP);
static_assert(static_cast<int>(a::IBV_PORT_DOWN) == IBV_PORT_DOWN);
static_assert(static_cast<int>(a::IBV_PORT_INIT) == IBV_PORT_INIT);
static_assert(static_cast<int>(a::IBV_PORT_ARMED) == IBV_PORT_ARMED);
static_assert(static_cast<int>(a::IBV_PORT_ACTIVE) == IBV_PORT_ACTIVE);
static_assert(
    static_cast<int>(a::IBV_PORT_ACTIVE_DEFER) == IBV_PORT_ACTIVE_DEFER);
static_assert(
    static_cast<int>(a::IBV_LINK_LAYER_UNSPECIFIED) ==
    IBV_LINK_LAYER_UNSPECIFIED);
static_assert(
    static_cast<int>(a::IBV_LINK_LAYER_INFINIBAND) ==
    IBV_LINK_LAYER_INFINIBAND);
static_assert(
    static_cast<int>(a::IBV_LINK_LAYER_ETHERNET) == IBV_LINK_LAYER_ETHERNET);
static_assert(static_cast<int>(a::IBV_WC_SUCCESS) == IBV_WC_SUCCESS);
static_assert(
    static_cast<int>(a::IBV_WC_TM_RNDV_INCOMPLETE) ==
    IBV_WC_TM_RNDV_INCOMPLETE);
static_assert(static_cast<int>(a::IBV_WC_SEND) == IBV_WC_SEND);
static_assert(static_cast<int>(a::IBV_WC_FETCH_ADD) == IBV_WC_FETCH_ADD);
static_assert(static_cast<int>(a::IBV_WC_RECV) == IBV_WC_RECV);
static_assert(
    static_cast<int>(a::IBV_WC_RECV_RDMA_WITH_IMM) ==
    IBV_WC_RECV_RDMA_WITH_IMM);
static_assert(a::IBV_QP_DEST_QPN == IBV_QP_DEST_QPN);
static_assert(a::IBV_QP_MAX_DEST_RD_ATOMIC == IBV_QP_MAX_DEST_RD_ATOMIC);
static_assert(a::IBV_WR_ATOMIC_FETCH_AND_ADD == IBV_WR_ATOMIC_FETCH_AND_ADD);
static_assert(a::IBV_WR_RDMA_READ == IBV_WR_RDMA_READ);
static_assert(a::IBV_SEND_SIGNALED == IBV_SEND_SIGNALED);
static_assert(
    static_cast<unsigned int>(a::IBV_ACCESS_LOCAL_WRITE) ==
    IBV_ACCESS_LOCAL_WRITE);
static_assert(
    static_cast<unsigned int>(a::IBV_ACCESS_REMOTE_WRITE) ==
    IBV_ACCESS_REMOTE_WRITE);
static_assert(
    static_cast<unsigned int>(a::IBV_ACCESS_REMOTE_READ) ==
    IBV_ACCESS_REMOTE_READ);
static_assert(
    static_cast<unsigned int>(a::IBV_ACCESS_REMOTE_ATOMIC) ==
    IBV_ACCESS_REMOTE_ATOMIC);
static_assert(
    static_cast<unsigned int>(a::IBV_ACCESS_RELAXED_ORDERING) ==
    IBV_ACCESS_RELAXED_ORDERING);
static_assert(m::MLX5DV_OBJ_QP == MLX5DV_OBJ_QP);
static_assert(m::MLX5DV_OBJ_CQ == MLX5DV_OBJ_CQ);
static_assert(m::MLX5_SND_DBR == MLX5_SND_DBR);
static_assert(m::MLX5_RCV_DBR == MLX5_RCV_DBR);
#endif

TEST(IbVerbsAbiTest, LayoutsMatchRdmaCoreHeaders) {
#ifndef HAS_RDMA_CORE_HEADERS
  GTEST_SKIP() << "the build host has no rdma-core headers";
#endif
}
