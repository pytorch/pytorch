#pragma once

#include <cstddef>
#include <cstdint>

// Binary layouts of the libibverbs objects that this library uses. They match
// the public rdma-core header <infiniband/verbs.h>, which keeps these layouts
// stable. We define them here so that the build does not need the rdma-core
// headers. Objects that the library allocates (ibv_context, ibv_qp, ibv_cq)
// declare only the leading fields that we read.

namespace torch::distributed::rdma::abi {

struct ibv_device;
struct ibv_comp_channel;
struct ibv_srq;
struct ibv_ah;
struct ibv_mw;
struct ibv_context;

union ibv_gid;
struct ibv_device_attr;
struct ibv_port_attr;

struct ibv_pd;
struct ibv_mr;

struct ibv_cq;

struct ibv_qp_init_attr;
struct ibv_qp_attr;
struct ibv_qp;

} // namespace torch::distributed::rdma::abi
