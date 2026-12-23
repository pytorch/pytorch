// Test CUDA kernel for torch.distributed._ibverbs.mlx5.map_queues().
// One thread posts RDMA writes with immediate on the send queue, rings the
// doorbell, and polls the send and receive CQs. Write i copies src[i] to
// dst[i] with immediate data i. Stops at the first bad completion.

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

// mlx5 PRM segment layouts (ConnectX-4+); all multi-byte wire fields are
// big-endian.
struct WqeCtrlSeg {
  u32 opmod_idx_opcode;
  u32 qpn_ds;
  u32 signature_fm_ce_se;
  u32 imm;
};

struct WqeRaddrSeg {
  u64 raddr;
  u32 rkey;
  u32 reserved;
};

struct WqeDataSeg {
  u32 byte_count;
  u32 lkey;
  u64 addr;
};

struct Cqe64 {
  u32 rsvd0[9];
  u32 imm_inval_pkey;
  u32 rsvd1;
  u32 byte_cnt;
  u64 timestamp;
  u32 sop_drop_qpn;
  u16 wqe_counter;
  u8 signature;
  u8 op_own;
};

static_assert(sizeof(WqeCtrlSeg) == 16);
static_assert(sizeof(WqeRaddrSeg) == 16);
static_assert(sizeof(WqeDataSeg) == 16);
static_assert(sizeof(Cqe64) == 64);

// Keep field order in sync with _QueueArgs in test_ibverbs.py.
struct QueueArgs {
  u64 sq_buf;
  u64 sq_wqe_cnt;
  u64 sq_stride;
  u64 qpn;
  u64 sq_dbrec;
  u64 bf_reg;
  u64 send_cq_buf;
  u64 send_cq_cnt;
  u64 send_cq_dbrec;
  u64 rq_dbrec;
  u64 rq_wqe_cnt;
  u64 recv_cq_buf;
  u64 recv_cq_cnt;
  u64 recv_cq_dbrec;
  u64 cqe_size;
  u64 src_addr;
  u64 lkey;
  u64 dst_addr;
  u64 rkey;
};

constexpr u32 kOpcodeRdmaWriteImm = 0x09;
constexpr u32 kWqeCtrlCqUpdate = 0x08;
constexpr u32 kWqeNumDataSegments = 3;
constexpr u8 kCqeOpcodeReq = 0x0;
constexpr u8 kCqeOpcodeRespWriteImm = 0x1;
constexpr u32 kCqeOpcodeShift = 4;
constexpr u32 kCqeTailOpOwnShift = 56;
constexpr u32 kWqeIndexMask = 0xFFFF;
constexpr u32 kCqCounterMask = 0xFFFFFF;
constexpr u64 kTimeoutNs = 10000000000ull;

__device__ u16 be16(u16 x) {
  return static_cast<u16>((x >> 8) | (x << 8));
}

__device__ u32 be32(u32 x) {
  return __byte_perm(x, 0, 0x0123);
}

__device__ u64 be64(u64 x) {
  return (static_cast<u64>(be32(static_cast<u32>(x))) << 32) |
      be32(static_cast<u32>(x >> 32));
}

__device__ u64 now_ns() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ void store_sys_u32(u64 addr, u32 val) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(addr), "r"(val)
               : "memory");
}

__device__ void store_mmio_u64(u64 addr, u64 val) {
  asm volatile("st.mmio.relaxed.sys.global.u64 [%0], %1;" ::"l"(addr), "l"(val)
               : "memory");
}

// Polls CQE slot ci until its owner bit flips to (ci / cnt) & 1.
// Returns the last 8 bytes of the CQE (covering sop_drop_qpn, wqe_counter,
// signature, op_own), or 0 if deadline expires.
__device__ u64
poll_cqe_tail(u64 cq_buf, u64 cqe_cnt, u64 cqe_size, u32 ci, u64 deadline) {
  u64 tail_addr =
      cq_buf + (ci & (cqe_cnt - 1)) * cqe_size + cqe_size - sizeof(u64);
  u32 expected_owner = (ci / cqe_cnt) & 1;
  while (now_ns() < deadline) {
    u64 tail;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(tail)
                 : "l"(tail_addr)
                 : "memory");
    if (((tail >> kCqeTailOpOwnShift) & 1) == expected_owner) {
      return tail;
    }
  }
  return 0;
}

extern "C" __global__ void post_and_poll(
    const QueueArgs* q,
    int writes,
    u64* out) {
  u64 deadline = now_ns() + kTimeoutNs;
  for (u32 i = 0; i < static_cast<u32>(writes); ++i) {
    u64 wqe_addr = q->sq_buf + (i & (q->sq_wqe_cnt - 1)) * q->sq_stride;
    auto* ctrl = reinterpret_cast<volatile WqeCtrlSeg*>(wqe_addr);
    auto* raddr =
        reinterpret_cast<volatile WqeRaddrSeg*>(wqe_addr + sizeof(WqeCtrlSeg));
    auto* data = reinterpret_cast<volatile WqeDataSeg*>(
        wqe_addr + sizeof(WqeCtrlSeg) + sizeof(WqeRaddrSeg));

    u32 opmod_idx_opcode =
        be32(((i & kWqeIndexMask) << 8) | kOpcodeRdmaWriteImm);
    u32 qpn_ds = be32((static_cast<u32>(q->qpn) << 8) | kWqeNumDataSegments);
    ctrl->opmod_idx_opcode = opmod_idx_opcode;
    ctrl->qpn_ds = qpn_ds;
    ctrl->signature_fm_ce_se = be32(kWqeCtrlCqUpdate);
    ctrl->imm = be32(i);

    raddr->raddr = be64(q->dst_addr + sizeof(u64) * i);
    raddr->rkey = be32(static_cast<u32>(q->rkey));
    raddr->reserved = 0;

    data->byte_count = be32(sizeof(u64));
    data->lkey = be32(static_cast<u32>(q->lkey));
    data->addr = be64(q->src_addr + sizeof(u64) * i);

    __threadfence_system();
    store_sys_u32(q->sq_dbrec, be32((i + 1) & kWqeIndexMask));
    __threadfence_system();

    // Doorbell carries the first 8 bytes of the WQE control segment for the
    // next send index.
    u64 bell = (static_cast<u64>(be32(static_cast<u32>(q->qpn) << 8)) << 32) |
        be32(((i + 1) & kWqeIndexMask) << 8);
    store_mmio_u64(q->bf_reg, bell);

    u64 sent_tail =
        poll_cqe_tail(q->send_cq_buf, q->send_cq_cnt, q->cqe_size, i, deadline);
    u64 recv_tail = sent_tail
        ? poll_cqe_tail(
              q->recv_cq_buf, q->recv_cq_cnt, q->cqe_size, i, deadline)
        : 0;
    out[1] = sent_tail;
    out[2] = recv_tail;
    if (!sent_tail || !recv_tail) {
      return;
    }

    const auto* send_cqe = reinterpret_cast<const volatile Cqe64*>(
        q->send_cq_buf + (i & (q->send_cq_cnt - 1)) * q->cqe_size +
        q->cqe_size - sizeof(Cqe64));
    const auto* recv_cqe = reinterpret_cast<const volatile Cqe64*>(
        q->recv_cq_buf + (i & (q->recv_cq_cnt - 1)) * q->cqe_size +
        q->cqe_size - sizeof(Cqe64));
    u32 imm = be32(recv_cqe->imm_inval_pkey);
    u32 bytes = be32(recv_cqe->byte_cnt);
    out[3] = (static_cast<u64>(imm) << 32) | bytes;

    u8 send_opcode =
        static_cast<u8>((sent_tail >> kCqeTailOpOwnShift) >> kCqeOpcodeShift);
    u8 recv_opcode =
        static_cast<u8>((recv_tail >> kCqeTailOpOwnShift) >> kCqeOpcodeShift);
    u16 wqe_counter = be16(send_cqe->wqe_counter);
    if (send_opcode != kCqeOpcodeReq || recv_opcode != kCqeOpcodeRespWriteImm ||
        wqe_counter != (i & kWqeIndexMask) || imm != i ||
        bytes != sizeof(u64)) {
      return;
    }

    store_sys_u32(q->send_cq_dbrec, be32((i + 1) & kCqCounterMask));
    store_sys_u32(q->recv_cq_dbrec, be32((i + 1) & kCqCounterMask));
    store_sys_u32(q->rq_dbrec, be32((q->rq_wqe_cnt + i + 1) & kWqeIndexMask));
    out[0] = i + 1;
  }
}
