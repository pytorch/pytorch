#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5.h>

#if defined(__linux__) && defined(__GLIBC__)
#include <dlfcn.h>
#endif

#include <atomic>
#include <bit>
#include <cerrno>
#include <cstring>

#include <c10/util/Exception.h>
#include <c10/util/error.h>
#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5Abi.h>

namespace torch::distributed::ibverbs::mlx5 {

namespace {

struct Mlx5Lib {
  std::string error;
  int (*init_obj)(abi::mlx5dv_obj*, uint64_t) = nullptr;
  bool (*is_supported)(abi::ibv_device*) = nullptr;
};

Mlx5Lib loadMlx5() {
  Mlx5Lib lib;
#if !defined(__linux__) || !defined(__GLIBC__)
  lib.error = "mlx5 direct verbs are available only on Linux with glibc";
#else
  // MLX5_1.2 is the base version of mlx5dv_init_obj, so we do not get the
  // MLX5_1.0 compat entry point that has another struct layout.
  constexpr const char* kInitObj = "MLX5_1.2";
  constexpr const char* kIsSupported = "MLX5_1.8";
  void* h = dlopen("libmlx5.so.1", RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) {
    const char* e = dlerror();
    lib.error = std::string("cannot load libmlx5.so.1 (") +
        (e ? e : "unknown error") + "). Install the rdma-core mlx5 provider";
    return lib;
  }
  lib.init_obj = reinterpret_cast<decltype(lib.init_obj)>(
      dlvsym(h, "mlx5dv_init_obj", kInitObj));
  lib.is_supported = reinterpret_cast<decltype(lib.is_supported)>(
      dlvsym(h, "mlx5dv_is_supported", kIsSupported));
  if (lib.init_obj == nullptr || lib.is_supported == nullptr) {
    lib.init_obj = nullptr;
    lib.is_supported = nullptr;
    lib.error = std::string("libmlx5.so.1 does not have mlx5dv_init_obj@") +
        kInitObj + " and mlx5dv_is_supported@" + kIsSupported;
    dlclose(h);
  }
#endif
  return lib;
}

const Mlx5Lib& mlx5Lib() {
  static const Mlx5Lib lib = loadMlx5();
  return lib;
}

[[noreturn]] void fail(const std::string& device, const char* call, int rc) {
  int err = rc > 0 ? rc : (rc < -1 ? -rc : (errno != 0 ? errno : EIO));
  throw IbVerbsError(
      err,
      device + ": " + call + " failed: " + c10::utils::str_error(err) + ".");
}

uint64_t addr(const void* p) {
  return reinterpret_cast<uint64_t>(p);
}

CqInfo cqInfo(const abi::mlx5dv_cq& cq) {
  return CqInfo{
      .buf = addr(cq.buf),
      .dbrec = addr(cq.dbrec),
      .cqeCnt = cq.cqe_cnt,
      .cqeSize = cq.cqe_size,
      .cqn = cq.cqn};
}

constexpr uint8_t kCqeInvalidOpOwn = (0xFu << 4) | 1u;
// MLX5_INVALID_LKEY: terminates the scatter list of a receive WQE.
constexpr uint32_t kInvalidLkey = 0x100u;

constexpr uint32_t toBe32(uint32_t v) {
  uint8_t bytes[4] = {
      static_cast<uint8_t>(v >> 24),
      static_cast<uint8_t>(v >> 16),
      static_cast<uint8_t>(v >> 8),
      static_cast<uint8_t>(v),
  };
  return std::bit_cast<uint32_t>(bytes);
}

void storeReleaseU32(uint64_t addr, uint32_t val) {
  auto* ptr = reinterpret_cast<uint32_t*>(addr);
#if defined(__cpp_lib_atomic_ref)
  std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_release);
#else
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

void resetCqRing(const std::string& deviceName, const CqInfo& cq) {
  TORCH_CHECK(cq.cqeSize > 0, deviceName, ": cqe_size must be positive");
  TORCH_CHECK(
      cq.dbrec % alignof(uint32_t) == 0,
      deviceName,
      ": CQ doorbell record address is not 4-byte aligned");
  auto* base = reinterpret_cast<uint8_t*>(cq.buf);
  for (uint32_t i = 0; i < cq.cqeCnt; ++i) {
    base[static_cast<size_t>(i) * cq.cqeSize + cq.cqeSize - 1] =
        kCqeInvalidOpOwn;
  }
  storeReleaseU32(cq.dbrec, 0);
}

} // namespace

bool isAvailable() {
  return ibverbs::isAvailable() && mlx5Lib().error.empty();
}

std::string unavailableReason() {
  return ibverbs::isAvailable() ? mlx5Lib().error
                                : ibverbs::unavailableReason();
}

bool isSupported(Context& ctx) {
  if (!isAvailable()) {
    return false;
  }
  ibverbs::abi::ibv_context* handle = ctx.acquireChild();
  struct Guard {
    Context& ctx;
    ~Guard() {
      ctx.removeChild();
    }
  } guard{ctx};
  return mlx5Lib().is_supported(handle->device);
}

ExportedQueue::ExportedQueue(
    QueuePair::DataPathGuard guard,
    std::string deviceName,
    const QueueInfo& info)
    : deviceName_(std::move(deviceName)),
      info_(info),
      guard_(std::move(guard)) {}

ExportedQueue::~ExportedQueue() {
  close();
}

bool ExportedQueue::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return !guard_;
}

void ExportedQueue::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  guard_.release();
}

void ExportedQueue::initRings(bool postEmptyReceives) {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(guard_, deviceName_, ": the exported queue is closed");
  const bool postReceives = postEmptyReceives && info_.rqWqeCnt > 0;
  if (postReceives) {
    TORCH_CHECK_VALUE(
        info_.rqWqeCnt < 0x10000,
        deviceName_,
        ": rq_wqe_cnt (",
        info_.rqWqeCnt,
        ") must be less than 65536");
    TORCH_CHECK_VALUE(
        info_.rqStride >= 16,
        deviceName_,
        ": rq_stride (",
        info_.rqStride,
        ") must be at least 16");
    TORCH_CHECK(
        info_.rqDbrec % alignof(uint32_t) == 0,
        deviceName_,
        ": RQ doorbell record address is not 4-byte aligned");
  }
  resetCqRing(deviceName_, info_.sendCq);
  if (info_.recvCq.buf != info_.sendCq.buf) {
    resetCqRing(deviceName_, info_.recvCq);
  }
  if (postReceives) {
    auto* rq = reinterpret_cast<uint8_t*>(info_.rqBuf);
    const uint32_t invalidLkeyBe = toBe32(kInvalidLkey);
    for (uint32_t i = 0; i < info_.rqWqeCnt; ++i) {
      uint8_t* slot = rq + static_cast<size_t>(i) * info_.rqStride;
      std::memset(slot, 0, info_.rqStride);
      std::memcpy(slot + 4, &invalidLkeyBe, sizeof(invalidLkeyBe));
    }
    storeReleaseU32(info_.rqDbrec, toBe32(info_.rqWqeCnt));
  }
}

const QueueInfo& ExportedQueue::info() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(guard_, deviceName_, ": the exported queue is closed");
  return info_;
}

std::optional<QueueInfo> ExportedQueue::tryInfo() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!guard_) {
    return std::nullopt;
  }
  return info_;
}

c10::intrusive_ptr<ExportedQueue> exportQueue(
    const c10::intrusive_ptr<QueuePair>& qp) {
  TORCH_CHECK_VALUE(qp != nullptr, "export_queue needs a queue pair");
  if (!isAvailable()) {
    throw IbVerbsError(
        ENOSYS, qp->deviceName() + ": " + unavailableReason() + ".");
  }
  const auto& lib = mlx5Lib();
  QueueInfo info{};
  auto guard = qp->takeDataPath([&](abi::ibv_qp* q,
                                    abi::ibv_cq* sendCq,
                                    abi::ibv_cq* recvCq) {
    if (!lib.is_supported(q->context->device)) {
      throw IbVerbsError(
          EOPNOTSUPP,
          qp->deviceName() +
              ": mlx5dv_is_supported failed: the device does not use the mlx5"
              " provider.");
    }
    abi::mlx5dv_qp dvQp{};
    abi::mlx5dv_cq dvSend{};
    abi::mlx5dv_cq dvRecv{};
    abi::mlx5dv_obj obj{};
    obj.qp.in = q;
    obj.qp.out = &dvQp;
    obj.cq.in = sendCq;
    obj.cq.out = &dvSend;
    errno = 0;
    int rc = lib.init_obj(&obj, abi::MLX5DV_OBJ_QP | abi::MLX5DV_OBJ_CQ);
    if (rc != 0) {
      fail(qp->deviceName(), "mlx5dv_init_obj (QP and send CQ)", rc);
    }
    if (recvCq == sendCq) {
      dvRecv = dvSend;
    } else {
      abi::mlx5dv_obj recvObj{};
      recvObj.cq.in = recvCq;
      recvObj.cq.out = &dvRecv;
      errno = 0;
      rc = lib.init_obj(&recvObj, abi::MLX5DV_OBJ_CQ);
      if (rc != 0) {
        fail(qp->deviceName(), "mlx5dv_init_obj (receive CQ)", rc);
      }
    }
    TORCH_CHECK(
        dvQp.dbrec != nullptr && dvQp.sq.buf != nullptr &&
            dvQp.bf.reg != nullptr && dvSend.buf != nullptr &&
            dvSend.dbrec != nullptr && dvRecv.buf != nullptr &&
            dvRecv.dbrec != nullptr &&
            (dvQp.rq.wqe_cnt == 0 || dvQp.rq.buf != nullptr),
        qp->deviceName(),
        ": mlx5dv_init_obj returned incomplete queue addresses");
    info = QueueInfo{
        .qpn = q->qp_num,
        .sqBuf = addr(dvQp.sq.buf),
        .sqWqeCnt = dvQp.sq.wqe_cnt,
        .sqStride = dvQp.sq.stride,
        .rqBuf = addr(dvQp.rq.buf),
        .rqWqeCnt = dvQp.rq.wqe_cnt,
        .rqStride = dvQp.rq.stride,
        .sqDbrec = addr(dvQp.dbrec + abi::MLX5_SND_DBR),
        .rqDbrec = addr(dvQp.dbrec + abi::MLX5_RCV_DBR),
        .bfReg = addr(dvQp.bf.reg),
        .bfSize = dvQp.bf.size,
        .sendCq = cqInfo(dvSend),
        .recvCq = cqInfo(dvRecv)};
  });
  std::string deviceName = qp->deviceName();
  return c10::intrusive_ptr<ExportedQueue>::unsafe_steal_from_new(
      new ExportedQueue(std::move(guard), std::move(deviceName), info));
}

} // namespace torch::distributed::ibverbs::mlx5
