#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5.h>

#if defined(__linux__) && defined(__GLIBC__)
#include <dlfcn.h>
#endif

#include <cerrno>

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
  return CqInfo{addr(cq.buf), addr(cq.dbrec), cq.cqe_cnt, cq.cqe_size, cq.cqn};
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
        q->qp_num,
        addr(dvQp.sq.buf),
        dvQp.sq.wqe_cnt,
        dvQp.sq.stride,
        addr(dvQp.rq.buf),
        dvQp.rq.wqe_cnt,
        dvQp.rq.stride,
        addr(dvQp.dbrec + abi::MLX5_SND_DBR),
        addr(dvQp.dbrec + abi::MLX5_RCV_DBR),
        addr(dvQp.bf.reg),
        dvQp.bf.size,
        cqInfo(dvSend),
        cqInfo(dvRecv)};
  });
  std::string deviceName = qp->deviceName();
  return c10::intrusive_ptr<ExportedQueue>::unsafe_steal_from_new(
      new ExportedQueue(std::move(guard), std::move(deviceName), info));
}

} // namespace torch::distributed::ibverbs::mlx5
