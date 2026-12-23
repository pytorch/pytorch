#pragma once

#include <cstddef>
#include <cstdint>

// Forward declarations of the libibverbs objects referenced by the loaded
// function signatures. Subsequent changes add the binary struct layouts
// matching <infiniband/verbs.h> so the build needs no rdma-core headers.

namespace torch::distributed::ibverbs::abi {

struct ibv_device;
struct ibv_comp_channel;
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

} // namespace torch::distributed::ibverbs::abi
