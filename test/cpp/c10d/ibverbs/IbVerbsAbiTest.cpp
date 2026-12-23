// Compares the vendored layouts in torch/csrc/distributed/ibverbs with the
// rdma-core headers, if the build host has them.
#include <gtest/gtest.h>

#include <torch/csrc/distributed/ibverbs/IbVerbsAbi.h>
#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5Abi.h>

#if __has_include(<infiniband/verbs.h>) && __has_include(<infiniband/mlx5dv.h>)
constexpr bool kHasRdmaCoreHeaders = true;
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>

#include <cstddef>

namespace a = torch::distributed::ibverbs::abi;
namespace m = torch::distributed::ibverbs::mlx5::abi;

static_assert(sizeof(a::ibv_device_attr) == sizeof(::ibv_device_attr));
static_assert(
    offsetof(a::ibv_device_attr, node_guid) ==
    offsetof(::ibv_device_attr, node_guid));
static_assert(
    offsetof(a::ibv_device_attr, max_mr_size) ==
    offsetof(::ibv_device_attr, max_mr_size));
static_assert(
    offsetof(a::ibv_device_attr, vendor_part_id) ==
    offsetof(::ibv_device_attr, vendor_part_id));
static_assert(
    offsetof(a::ibv_device_attr, max_qp_rd_atom) ==
    offsetof(::ibv_device_attr, max_qp_rd_atom));
static_assert(
    offsetof(a::ibv_device_attr, max_qp_init_rd_atom) ==
    offsetof(::ibv_device_attr, max_qp_init_rd_atom));
static_assert(
    offsetof(a::ibv_device_attr, atomic_cap) ==
    offsetof(::ibv_device_attr, atomic_cap));
static_assert(
    offsetof(a::ibv_device_attr, phys_port_cnt) ==
    offsetof(::ibv_device_attr, phys_port_cnt));
// ibv_port_attr grows across rdma-core versions (e.g. active_speed_ex in v41);
// IbVerbs.cpp calls ibv_query_port@IBVERBS_1.1, which writes only the legacy
// prefix up to link_layer/flags.
static_assert(
    sizeof(a::ibv_port_attr) >=
        offsetof(::ibv_port_attr, flags) + sizeof(::ibv_port_attr::flags),
    "ibv_port_attr prefix size");
static_assert(
    offsetof(a::ibv_port_attr, state) == offsetof(::ibv_port_attr, state));
static_assert(
    offsetof(a::ibv_port_attr, max_mtu) == offsetof(::ibv_port_attr, max_mtu));
static_assert(
    offsetof(a::ibv_port_attr, active_mtu) ==
    offsetof(::ibv_port_attr, active_mtu));
static_assert(
    offsetof(a::ibv_port_attr, gid_tbl_len) ==
    offsetof(::ibv_port_attr, gid_tbl_len));
static_assert(
    offsetof(a::ibv_port_attr, lid) == offsetof(::ibv_port_attr, lid));
static_assert(
    offsetof(a::ibv_port_attr, active_width) ==
    offsetof(::ibv_port_attr, active_width));
static_assert(
    offsetof(a::ibv_port_attr, active_speed) ==
    offsetof(::ibv_port_attr, active_speed));
static_assert(
    offsetof(a::ibv_port_attr, phys_state) ==
    offsetof(::ibv_port_attr, phys_state));
static_assert(
    offsetof(a::ibv_port_attr, link_layer) ==
    offsetof(::ibv_port_attr, link_layer));
static_assert(
    offsetof(a::ibv_port_attr, flags) == offsetof(::ibv_port_attr, flags));
static_assert(sizeof(a::ibv_wc) == sizeof(::ibv_wc));
static_assert(offsetof(a::ibv_wc, status) == offsetof(::ibv_wc, status));
static_assert(offsetof(a::ibv_wc, opcode) == offsetof(::ibv_wc, opcode));
static_assert(offsetof(a::ibv_wc, byte_len) == offsetof(::ibv_wc, byte_len));
static_assert(offsetof(a::ibv_wc, imm_data) == offsetof(::ibv_wc, imm_data));
static_assert(offsetof(a::ibv_wc, qp_num) == offsetof(::ibv_wc, qp_num));
static_assert(offsetof(a::ibv_wc, wc_flags) == offsetof(::ibv_wc, wc_flags));
static_assert(offsetof(a::ibv_mr, addr) == offsetof(::ibv_mr, addr));
static_assert(offsetof(a::ibv_mr, length) == offsetof(::ibv_mr, length));
static_assert(offsetof(a::ibv_mr, lkey) == offsetof(::ibv_mr, lkey));
static_assert(offsetof(a::ibv_mr, rkey) == offsetof(::ibv_mr, rkey));
static_assert(sizeof(a::ibv_global_route) == sizeof(::ibv_global_route));
static_assert(sizeof(a::ibv_ah_attr) == sizeof(::ibv_ah_attr));
static_assert(offsetof(a::ibv_ah_attr, dlid) == offsetof(::ibv_ah_attr, dlid));
static_assert(
    offsetof(a::ibv_ah_attr, is_global) == offsetof(::ibv_ah_attr, is_global));
static_assert(
    offsetof(a::ibv_ah_attr, port_num) == offsetof(::ibv_ah_attr, port_num));
static_assert(sizeof(a::ibv_qp_cap) == sizeof(::ibv_qp_cap));
static_assert(sizeof(a::ibv_qp_init_attr) == sizeof(::ibv_qp_init_attr));
static_assert(
    offsetof(a::ibv_qp_init_attr, send_cq) ==
    offsetof(::ibv_qp_init_attr, send_cq));
static_assert(
    offsetof(a::ibv_qp_init_attr, cap) == offsetof(::ibv_qp_init_attr, cap));
static_assert(
    offsetof(a::ibv_qp_init_attr, qp_type) ==
    offsetof(::ibv_qp_init_attr, qp_type));
static_assert(sizeof(a::ibv_qp_attr) == sizeof(::ibv_qp_attr));
static_assert(
    offsetof(a::ibv_qp_attr, path_mtu) == offsetof(::ibv_qp_attr, path_mtu));
static_assert(
    offsetof(a::ibv_qp_attr, dest_qp_num) ==
    offsetof(::ibv_qp_attr, dest_qp_num));
static_assert(
    offsetof(a::ibv_qp_attr, qp_access_flags) ==
    offsetof(::ibv_qp_attr, qp_access_flags));
static_assert(
    offsetof(a::ibv_qp_attr, ah_attr) == offsetof(::ibv_qp_attr, ah_attr));
static_assert(
    offsetof(a::ibv_qp_attr, pkey_index) ==
    offsetof(::ibv_qp_attr, pkey_index));
static_assert(
    offsetof(a::ibv_qp_attr, max_rd_atomic) ==
    offsetof(::ibv_qp_attr, max_rd_atomic));
static_assert(
    offsetof(a::ibv_qp_attr, max_dest_rd_atomic) ==
    offsetof(::ibv_qp_attr, max_dest_rd_atomic));
static_assert(
    offsetof(a::ibv_qp_attr, min_rnr_timer) ==
    offsetof(::ibv_qp_attr, min_rnr_timer));
static_assert(
    offsetof(a::ibv_qp_attr, port_num) == offsetof(::ibv_qp_attr, port_num));
static_assert(
    offsetof(a::ibv_qp_attr, timeout) == offsetof(::ibv_qp_attr, timeout));
static_assert(
    offsetof(a::ibv_qp_attr, rnr_retry) == offsetof(::ibv_qp_attr, rnr_retry));
static_assert(
    offsetof(a::ibv_qp_attr, rate_limit) ==
    offsetof(::ibv_qp_attr, rate_limit));
static_assert(sizeof(a::ibv_sge) == sizeof(::ibv_sge));
static_assert(sizeof(a::ibv_send_wr) == sizeof(::ibv_send_wr));
static_assert(
    offsetof(a::ibv_send_wr, sg_list) == offsetof(::ibv_send_wr, sg_list));
static_assert(
    offsetof(a::ibv_send_wr, opcode) == offsetof(::ibv_send_wr, opcode));
static_assert(
    offsetof(a::ibv_send_wr, send_flags) ==
    offsetof(::ibv_send_wr, send_flags));
static_assert(
    offsetof(a::ibv_send_wr, imm_data) == offsetof(::ibv_send_wr, imm_data));
static_assert(offsetof(a::ibv_send_wr, wr) == offsetof(::ibv_send_wr, wr));
static_assert(
    offsetof(a::ibv_send_wr, wr.atomic.compare_add) ==
    offsetof(::ibv_send_wr, wr.atomic.compare_add));
static_assert(
    offsetof(a::ibv_send_wr, wr.atomic.rkey) ==
    offsetof(::ibv_send_wr, wr.atomic.rkey));
static_assert(
    offsetof(a::ibv_send_wr, wr.rdma.rkey) ==
    offsetof(::ibv_send_wr, wr.rdma.rkey));
static_assert(sizeof(a::ibv_recv_wr) == sizeof(::ibv_recv_wr));
static_assert(offsetof(a::ibv_qp, context) == offsetof(::ibv_qp, context));
static_assert(offsetof(a::ibv_qp, qp_num) == offsetof(::ibv_qp, qp_num));
static_assert(offsetof(a::ibv_qp, qp_type) == offsetof(::ibv_qp, qp_type));
static_assert(offsetof(a::ibv_cq, cqe) == offsetof(::ibv_cq, cqe));
static_assert(sizeof(a::ibv_context_ops) == sizeof(::ibv_context_ops));
static_assert(
    offsetof(a::ibv_context_ops, poll_cq) ==
    offsetof(::ibv_context_ops, poll_cq));
static_assert(
    offsetof(a::ibv_context_ops, post_send) ==
    offsetof(::ibv_context_ops, post_send));
static_assert(
    offsetof(a::ibv_context_ops, post_recv) ==
    offsetof(::ibv_context_ops, post_recv));
static_assert(
    offsetof(a::ibv_context, device) == offsetof(::ibv_context, device));
static_assert(offsetof(a::ibv_context, ops) == offsetof(::ibv_context, ops));
static_assert(
    offsetof(a::ibv_context, num_comp_vectors) ==
    offsetof(::ibv_context, num_comp_vectors));
// mlx5dv_qp, mlx5dv_cq, and mlx5dv_obj append new fields across rdma-core
// versions (e.g. mlx5dv_obj::devx after v39); Mlx5.cpp leaves comp_mask=0 and
// only passes MLX5DV_OBJ_QP / MLX5DV_OBJ_CQ.
static_assert(
    sizeof(m::mlx5dv_qp) >=
        offsetof(::mlx5dv_qp, comp_mask) + sizeof(::mlx5dv_qp::comp_mask),
    "mlx5dv_qp prefix size");
static_assert(offsetof(m::mlx5dv_qp, sq) == offsetof(::mlx5dv_qp, sq));
static_assert(
    offsetof(m::mlx5dv_qp, sq.wqe_cnt) == offsetof(::mlx5dv_qp, sq.wqe_cnt));
static_assert(
    offsetof(m::mlx5dv_qp, sq.stride) == offsetof(::mlx5dv_qp, sq.stride));
static_assert(offsetof(m::mlx5dv_qp, rq) == offsetof(::mlx5dv_qp, rq));
static_assert(
    offsetof(m::mlx5dv_qp, rq.wqe_cnt) == offsetof(::mlx5dv_qp, rq.wqe_cnt));
static_assert(
    offsetof(m::mlx5dv_qp, rq.stride) == offsetof(::mlx5dv_qp, rq.stride));
static_assert(offsetof(m::mlx5dv_qp, bf) == offsetof(::mlx5dv_qp, bf));
static_assert(offsetof(m::mlx5dv_qp, bf.reg) == offsetof(::mlx5dv_qp, bf.reg));
static_assert(
    offsetof(m::mlx5dv_qp, bf.size) == offsetof(::mlx5dv_qp, bf.size));
static_assert(offsetof(m::mlx5dv_qp, dbrec) == offsetof(::mlx5dv_qp, dbrec));
static_assert(
    offsetof(m::mlx5dv_qp, comp_mask) == offsetof(::mlx5dv_qp, comp_mask));
static_assert(
    sizeof(m::mlx5dv_cq) >=
        offsetof(::mlx5dv_cq, comp_mask) + sizeof(::mlx5dv_cq::comp_mask),
    "mlx5dv_cq prefix size");
static_assert(offsetof(m::mlx5dv_cq, buf) == offsetof(::mlx5dv_cq, buf));
static_assert(offsetof(m::mlx5dv_cq, dbrec) == offsetof(::mlx5dv_cq, dbrec));
static_assert(
    offsetof(m::mlx5dv_cq, cqe_cnt) == offsetof(::mlx5dv_cq, cqe_cnt));
static_assert(
    offsetof(m::mlx5dv_cq, cqe_size) == offsetof(::mlx5dv_cq, cqe_size));
static_assert(offsetof(m::mlx5dv_cq, cq_uar) == offsetof(::mlx5dv_cq, cq_uar));
static_assert(offsetof(m::mlx5dv_cq, cqn) == offsetof(::mlx5dv_cq, cqn));
static_assert(
    offsetof(m::mlx5dv_cq, comp_mask) == offsetof(::mlx5dv_cq, comp_mask));
static_assert(
    sizeof(m::mlx5dv_obj) >=
        offsetof(::mlx5dv_obj, cq) + sizeof(::mlx5dv_obj::cq),
    "mlx5dv_obj prefix size");
static_assert(offsetof(m::mlx5dv_obj, qp) == offsetof(::mlx5dv_obj, qp));
static_assert(offsetof(m::mlx5dv_obj, cq) == offsetof(::mlx5dv_obj, cq));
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
#else
constexpr bool kHasRdmaCoreHeaders = false;
#endif

TEST(IbVerbsAbiTest, LayoutsMatchRdmaCoreHeaders) {
  if constexpr (!kHasRdmaCoreHeaders) {
    GTEST_SKIP() << "the build host has no rdma-core headers";
  }
}
