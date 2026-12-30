#include <torch/csrc/distributed/ibverbs/IbVerbs.h>

#include <arpa/inet.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>

#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/util/error.h>

namespace torch::distributed::ibverbs {

namespace {

#if defined(__linux__) && defined(__GLIBC__)
// Symbol versions pin the ABI of each call. IBVERBS_1.1 avoids the IBVERBS_1.0
// compat entry points that have older struct layouts. Note that
// ibv_query_port@IBVERBS_1.1 itself writes only the 48-byte
// _compat_ibv_port_attr prefix (through flags), so callers zero-initialize
// abi::ibv_port_attr and read only fields within that prefix.
constexpr const char* kVerbsBase = "IBVERBS_1.1";
constexpr const char* kVerbsRegMrIova2 = "IBVERBS_1.8";
constexpr const char* kVerbsDmabuf = "IBVERBS_1.12";
#endif

constexpr unsigned int kWcWithImm = 1 << 1;

struct VerbsLib {
  std::string error;
  abi::ibv_device** (*get_device_list)(int*) = nullptr;
  void (*free_device_list)(abi::ibv_device**) = nullptr;
  const char* (*get_device_name)(abi::ibv_device*) = nullptr;
  uint64_t (*get_device_guid)(abi::ibv_device*) = nullptr;
  abi::ibv_context* (*open_device)(abi::ibv_device*) = nullptr;
  int (*close_device)(abi::ibv_context*) = nullptr;
  int (*query_device)(abi::ibv_context*, abi::ibv_device_attr*) = nullptr;
  int (*query_port)(abi::ibv_context*, uint8_t, abi::ibv_port_attr*) = nullptr;
  int (*query_gid)(abi::ibv_context*, uint8_t, int, abi::ibv_gid*) = nullptr;
  abi::ibv_pd* (*alloc_pd)(abi::ibv_context*) = nullptr;
  int (*dealloc_pd)(abi::ibv_pd*) = nullptr;
  int (*dereg_mr)(abi::ibv_mr*) = nullptr;
  abi::ibv_cq* (
      *create_cq)(abi::ibv_context*, int, void*, abi::ibv_comp_channel*, int) =
      nullptr;
  int (*destroy_cq)(abi::ibv_cq*) = nullptr;
  abi::ibv_qp* (*create_qp)(abi::ibv_pd*, abi::ibv_qp_init_attr*) = nullptr;
  int (*modify_qp)(abi::ibv_qp*, abi::ibv_qp_attr*, int) = nullptr;
  int (*query_qp)(
      abi::ibv_qp*,
      abi::ibv_qp_attr*,
      int,
      abi::ibv_qp_init_attr*) = nullptr;
  int (*destroy_qp)(abi::ibv_qp*) = nullptr;
  const char* (*wc_status_str)(int) = nullptr;
  abi::ibv_mr* (
      *reg_mr_iova2)(abi::ibv_pd*, void*, size_t, uint64_t, unsigned int) =
      nullptr;
  abi::ibv_mr* (
      *reg_dmabuf_mr)(abi::ibv_pd*, uint64_t, size_t, uint64_t, int, int) =
      nullptr;
};

#if defined(__linux__) && defined(__GLIBC__)
template <typename Fn>
bool loadSymbol(void* handle, const char* name, const char* version, Fn& fn) {
  fn = reinterpret_cast<Fn>(dlvsym(handle, name, version));
  return fn != nullptr;
}

std::string dlerrorString() {
  const char* e = dlerror();
  return e ? e : "unknown error";
}
#endif

VerbsLib loadVerbs() {
  VerbsLib lib;
#if !defined(__linux__) || !defined(__GLIBC__)
  lib.error = "ibverbs is available only on Linux with glibc";
  return lib;
#else
  void* h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) {
    lib.error = "cannot load libibverbs.so.1 (" + dlerrorString() +
        "). Install rdma-core";
    return lib;
  }
  std::vector<std::string> missing;
  auto required = [&](const char* name, auto& fn) {
    if (!loadSymbol(h, name, kVerbsBase, fn)) {
      missing.emplace_back(name);
    }
  };
  required("ibv_get_device_list", lib.get_device_list);
  required("ibv_free_device_list", lib.free_device_list);
  required("ibv_get_device_name", lib.get_device_name);
  required("ibv_get_device_guid", lib.get_device_guid);
  required("ibv_open_device", lib.open_device);
  required("ibv_close_device", lib.close_device);
  required("ibv_query_device", lib.query_device);
  required("ibv_query_port", lib.query_port);
  required("ibv_query_gid", lib.query_gid);
  required("ibv_alloc_pd", lib.alloc_pd);
  required("ibv_dealloc_pd", lib.dealloc_pd);
  required("ibv_dereg_mr", lib.dereg_mr);
  required("ibv_create_cq", lib.create_cq);
  required("ibv_destroy_cq", lib.destroy_cq);
  required("ibv_create_qp", lib.create_qp);
  required("ibv_modify_qp", lib.modify_qp);
  required("ibv_query_qp", lib.query_qp);
  required("ibv_destroy_qp", lib.destroy_qp);
  required("ibv_wc_status_str", lib.wc_status_str);
  if (!missing.empty()) {
    std::string names;
    for (const auto& name : missing) {
      names += (names.empty() ? "" : ", ") + name;
    }
    dlclose(h);
    VerbsLib out;
    out.error = "libibverbs.so.1 does not have these " +
        std::string(kVerbsBase) + " symbols: " + names;
    return out;
  }
  if (!loadSymbol(h, "ibv_reg_mr_iova2", kVerbsRegMrIova2, lib.reg_mr_iova2)) {
    dlclose(h);
    VerbsLib out;
    out.error = "libibverbs.so.1 does not have ibv_reg_mr_iova2@" +
        std::string(kVerbsRegMrIova2) + " (rdma-core 28 or later is required)";
    return out;
  }
  loadSymbol(h, "ibv_reg_dmabuf_mr", kVerbsDmabuf, lib.reg_dmabuf_mr);
  return lib;
#endif
}

const VerbsLib& verbsLib() {
  static const VerbsLib lib = loadVerbs();
  return lib;
}

const VerbsLib& verbs() {
  const auto& lib = verbsLib();
  TORCH_CHECK(lib.error.empty(), "ibverbs is not available: ", lib.error);
  return lib;
}

uint64_t fromBigEndian64(uint64_t value) {
  uint8_t bytes[8];
  std::memcpy(bytes, &value, sizeof(bytes));
  uint64_t out = 0;
  for (uint8_t b : bytes) {
    out = (out << 8) | b;
  }
  return out;
}

int errnoOf(int rc) {
  if (rc > 0) {
    return rc;
  }
  if (rc < -1) {
    return -rc;
  }
  return errno != 0 ? errno : EIO;
}

int lastErrno() {
  return errno != 0 ? errno : EIO;
}

std::string hint(const std::string& call, int err) {
  if (call.starts_with("ibv_reg")) {
    if (err == ENOMEM) {
      return " Examine the locked memory limit (ulimit -l).";
    }
    if (call == "ibv_reg_dmabuf_mr" &&
        (err == EOPNOTSUPP || err == EPROTONOSUPPORT)) {
      return " The kernel or the RDMA driver does not support DMA-BUF memory"
             " regions (Linux 5.12 or later is necessary).";
    }
    if (err == EFAULT || err == EINVAL) {
      return " Make sure that the address range is correct and that the"
             " memory can be registered.";
    }
  }
  if (call == "ibv_modify_qp (RTR)" && (err == EINVAL || err == ENODATA)) {
    return " Examine the GID index, the path MTU, and the remote queue pair"
           " data.";
  }
  return "";
}

[[noreturn]] void fail(
    const std::string& device,
    const std::string& call,
    int err) {
  throw IbVerbsError(
      err,
      device + ": " + call + " failed: " + c10::utils::str_error(err) + "." +
          hint(call, err));
}

} // namespace

bool isAvailable() {
  return verbsLib().error.empty();
}

std::string unavailableReason() {
  return verbsLib().error;
}

bool hasDmabuf() {
  return isAvailable() && verbsLib().reg_dmabuf_mr != nullptr;
}

std::string QPInfo::toBytes() const {
  std::string out(kWireSize, '\0');
  auto* p = reinterpret_cast<uint8_t*>(out.data());
  uint32_t qpn = htonl(qpNum);
  uint32_t psnBe = htonl(psn);
  uint16_t lidBe = htons(lid);
  std::memcpy(p, &qpn, 4);
  std::memcpy(p + 4, &psnBe, 4);
  std::memcpy(p + 8, &lidBe, 2);
  std::memcpy(p + 10, gid.data(), 16);
  p[26] = port;
  p[27] = mtu;
  return out;
}

void QPInfo::validate(uint32_t qpNum, uint32_t psn, uint8_t port, uint8_t mtu) {
  TORCH_CHECK_VALUE(qpNum <= 0xFFFFFF, "qp_num must be a 24-bit value");
  TORCH_CHECK_VALUE(psn <= 0xFFFFFF, "psn must be a 24-bit value");
  TORCH_CHECK_VALUE(port >= 1, "port must be 1 or more");
  TORCH_CHECK_VALUE(
      mtu >= 1 && mtu <= 5, "mtu must be an ibv_mtu value from 1 to 5");
}

QPInfo QPInfo::fromBytes(const std::string& data) {
  TORCH_CHECK_VALUE(
      data.size() == kWireSize,
      "QPInfo data must have ",
      kWireSize,
      " bytes, but it has ",
      data.size());
  const auto* p = reinterpret_cast<const uint8_t*>(data.data());
  QPInfo info{};
  uint32_t qpn = 0;
  uint32_t psnBe = 0;
  uint16_t lidBe = 0;
  std::memcpy(&qpn, p, 4);
  std::memcpy(&psnBe, p + 4, 4);
  std::memcpy(&lidBe, p + 8, 2);
  std::memcpy(info.gid.data(), p + 10, 16);
  info.qpNum = ntohl(qpn);
  info.psn = ntohl(psnBe);
  info.lid = ntohs(lidBe);
  info.port = p[26];
  info.mtu = p[27];
  validate(info.qpNum, info.psn, info.port, info.mtu);
  return info;
}

std::string WorkCompletion::statusStr() const {
  const char* s = verbs().wc_status_str(status);
  return s ? s : "unknown";
}

std::vector<DeviceInfo> getDeviceList() {
  const auto& lib = verbs();
  int num = 0;
  errno = 0;
  abi::ibv_device** list = lib.get_device_list(&num);
  if (list == nullptr) {
    fail("libibverbs", "ibv_get_device_list", lastErrno());
  }
  std::vector<DeviceInfo> out;
  out.reserve(num);
  for (int i = 0; i < num; i++) {
    out.push_back(
        {.name = lib.get_device_name(list[i]),
         .guid = fromBigEndian64(lib.get_device_guid(list[i]))});
  }
  lib.free_device_list(list);
  return out;
}

Context::Context(std::string name, abi::ibv_context* ctx)
    : name_(std::move(name)), ctx_(ctx) {}

c10::intrusive_ptr<Context> Context::open(const std::string& name) {
  const auto& lib = verbs();
  int num = 0;
  errno = 0;
  abi::ibv_device** list = lib.get_device_list(&num);
  if (list == nullptr) {
    fail(name, "ibv_get_device_list", lastErrno());
  }
  abi::ibv_context* ctx = nullptr;
  bool found = false;
  int err = 0;
  std::string names;
  for (int i = 0; i < num; i++) {
    const char* devName = lib.get_device_name(list[i]);
    names += (names.empty() ? "" : ", ") + std::string(devName);
    if (name == devName) {
      found = true;
      errno = 0;
      ctx = lib.open_device(list[i]);
      err = lastErrno();
      break;
    }
  }
  lib.free_device_list(list);
  TORCH_CHECK_VALUE(
      found,
      "no ibverbs device has the name '",
      name,
      "'. The devices are: ",
      names.empty() ? "none" : names);
  if (ctx == nullptr) {
    fail(name, "ibv_open_device", err);
  }
  return c10::intrusive_ptr<Context>::unsafe_steal_from_new(
      new Context(name, ctx));
}

Context::~Context() {
  if (ctx_ != nullptr) {
    errno = 0;
    int rc = verbsLib().close_device(ctx_);
    if (rc != 0) {
      int err = errnoOf(rc);
      LOG(WARNING) << name_ << ": ibv_close_device failed: "
                   << c10::utils::str_error(err);
    }
  }
}

bool Context::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return ctx_ == nullptr;
}

void Context::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ctx_ == nullptr) {
    return;
  }
  int open = children_.load();
  TORCH_CHECK(
      open == 0,
      name_,
      ": cannot close the context because ",
      open,
      " protection domains or completion queues that use it are open."
      " Close them first.");
  auto* ctx = std::exchange(ctx_, nullptr);
  errno = 0;
  int rc = verbs().close_device(ctx);
  if (rc != 0) {
    int err = errnoOf(rc);
    fail(name_, "ibv_close_device", err);
  }
}

abi::ibv_context* Context::acquireChild() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(ctx_ != nullptr, name_, ": the context is closed");
  children_++;
  return ctx_;
}

void Context::removeChild() {
  children_--;
}

PortAttr Context::queryPort(uint8_t port) {
  TORCH_CHECK_VALUE(port >= 1, "port must be 1 or more");
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(ctx_ != nullptr, name_, ": the context is closed");
  abi::ibv_port_attr a{};
  errno = 0;
  int rc = verbs().query_port(ctx_, port, &a);
  if (rc != 0) {
    int err = errnoOf(rc);
    fail(name_, "ibv_query_port (port " + std::to_string(port) + ")", err);
  }
  return PortAttr{
      .state = a.state,
      .maxMtu = a.max_mtu,
      .activeMtu = a.active_mtu,
      .gidTblLen = a.gid_tbl_len,
      .portCapFlags = a.port_cap_flags,
      .maxMsgSz = a.max_msg_sz,
      .lid = a.lid,
      .activeWidth = a.active_width,
      .activeSpeed = a.active_speed,
      .physState = a.phys_state,
      .linkLayer = a.link_layer};
}

Gid Context::queryGid(uint8_t port, int index) {
  TORCH_CHECK_VALUE(port >= 1, "port must be 1 or more");
  TORCH_CHECK_VALUE(index >= 0, "gid index must not be negative");
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(ctx_ != nullptr, name_, ": the context is closed");
  abi::ibv_gid gid{};
  errno = 0;
  int rc = verbs().query_gid(ctx_, port, index, &gid);
  if (rc != 0) {
    int err = errnoOf(rc);
    fail(
        name_,
        "ibv_query_gid (port " + std::to_string(port) + ", index " +
            std::to_string(index) + ")",
        err);
  }
  Gid out;
  std::memcpy(out.data(), gid.raw, out.size());
  return out;
}

DeviceAttr Context::queryDevice() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(ctx_ != nullptr, name_, ": the context is closed");
  abi::ibv_device_attr a{};
  errno = 0;
  int rc = verbs().query_device(ctx_, &a);
  if (rc != 0) {
    fail(name_, "ibv_query_device", errnoOf(rc));
  }
  return DeviceAttr{
      .fwVer = std::string(a.fw_ver, strnlen(a.fw_ver, sizeof(a.fw_ver))),
      .nodeGuid = fromBigEndian64(a.node_guid),
      .vendorId = a.vendor_id,
      .vendorPartId = a.vendor_part_id,
      .hwVer = a.hw_ver,
      .maxQp = a.max_qp,
      .maxQpWr = a.max_qp_wr,
      .maxSge = a.max_sge,
      .maxCq = a.max_cq,
      .maxCqe = a.max_cqe,
      .maxMr = a.max_mr,
      .maxMrSize = a.max_mr_size,
      .maxPd = a.max_pd,
      .maxQpRdAtom = a.max_qp_rd_atom,
      .maxQpInitRdAtom = a.max_qp_init_rd_atom,
      .atomicCap = a.atomic_cap,
      .physPortCnt = a.phys_port_cnt};
}

c10::intrusive_ptr<ProtectionDomain> Context::allocPd() {
  const auto& lib = verbs();
  abi::ibv_context* ctx = acquireChild();
  errno = 0;
  abi::ibv_pd* pd = lib.alloc_pd(ctx);
  if (pd == nullptr) {
    int err = lastErrno();
    removeChild();
    fail(name_, "ibv_alloc_pd", err);
  }
  try {
    return c10::make_intrusive<ProtectionDomain>(
        c10::intrusive_ptr<Context>::unsafe_reclaim_from_nonowning(this), pd);
  } catch (...) {
    lib.dealloc_pd(pd);
    removeChild();
    throw;
  }
}

c10::intrusive_ptr<CompletionQueue> Context::createCq(int cqe) {
  TORCH_CHECK_VALUE(cqe > 0, "cqe must be positive, but it is ", cqe);
  const auto& lib = verbs();
  abi::ibv_context* ctx = acquireChild();
  errno = 0;
  abi::ibv_cq* cq = lib.create_cq(ctx, cqe, nullptr, nullptr, 0);
  if (cq == nullptr) {
    int err = lastErrno();
    removeChild();
    fail(name_, "ibv_create_cq (cqe " + std::to_string(cqe) + ")", err);
  }
  try {
    return c10::intrusive_ptr<CompletionQueue>::unsafe_steal_from_new(
        new CompletionQueue(
            c10::intrusive_ptr<Context>::unsafe_reclaim_from_nonowning(this),
            cq));
  } catch (...) {
    lib.destroy_cq(cq);
    removeChild();
    throw;
  }
}

ProtectionDomain::ProtectionDomain(
    c10::intrusive_ptr<Context> context,
    abi::ibv_pd* pd)
    : context_(std::move(context)), pd_(pd) {}

ProtectionDomain::~ProtectionDomain() {
  if (pd_ != nullptr) {
    errno = 0;
    int rc = verbsLib().dealloc_pd(pd_);
    if (rc != 0) {
      int err = errnoOf(rc);
      LOG(WARNING) << context_->name()
                   << ": ibv_dealloc_pd failed: " << c10::utils::str_error(err);
    }
    context_->removeChild();
  }
}

bool ProtectionDomain::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return pd_ == nullptr;
}

void ProtectionDomain::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pd_ == nullptr) {
    return;
  }
  int open = children_.load();
  TORCH_CHECK(
      open == 0,
      context_->name(),
      ": cannot close the protection domain because ",
      open,
      " memory regions or queue pairs that use it are open. Close them first.");
  errno = 0;
  int rc = verbs().dealloc_pd(pd_);
  if (rc != 0) {
    fail(context_->name(), "ibv_dealloc_pd", errnoOf(rc));
  }
  pd_ = nullptr;
  context_->removeChild();
}

abi::ibv_pd* ProtectionDomain::acquireChild() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(
      pd_ != nullptr, context_->name(), ": the protection domain is closed");
  children_++;
  return pd_;
}

void ProtectionDomain::removeChild() {
  children_--;
}

c10::intrusive_ptr<MemoryRegion> ProtectionDomain::regMr(
    uint64_t addr,
    size_t length,
    unsigned int access) {
  TORCH_CHECK_VALUE(length > 0, "the memory region length must be positive");
  const auto& lib = verbs();
  abi::ibv_pd* pd = acquireChild();
  errno = 0;
  // ibv_reg_mr_iova2 accepts the optional access flags (for example relaxed
  // ordering) and removes them when the kernel does not support them.
  abi::ibv_mr* mr =
      lib.reg_mr_iova2(pd, reinterpret_cast<void*>(addr), length, addr, access);
  if (mr == nullptr) {
    int err = lastErrno();
    removeChild();
    fail(context_->name(), "ibv_reg_mr", err);
  }
  try {
    return c10::make_intrusive<MemoryRegion>(
        c10::intrusive_ptr<ProtectionDomain>::unsafe_reclaim_from_nonowning(
            this),
        mr,
        addr);
  } catch (...) {
    lib.dereg_mr(mr);
    removeChild();
    throw;
  }
}

c10::intrusive_ptr<MemoryRegion> ProtectionDomain::regDmabufMr(
    uint64_t offset,
    size_t length,
    uint64_t iova,
    int fd,
    unsigned int access) {
  TORCH_CHECK_VALUE(length > 0, "the memory region length must be positive");
  TORCH_CHECK_VALUE(
      fd >= 0, "the DMA-BUF file descriptor must not be negative");
  const auto& lib = verbs();
  if (lib.reg_dmabuf_mr == nullptr) {
    throw IbVerbsError(
        ENOSYS,
        context_->name() +
            ": ibv_reg_dmabuf_mr is not available. It needs libibverbs with"
            " ibv_reg_dmabuf_mr@IBVERBS_1.12 (rdma-core 34 or later).");
  }
  abi::ibv_pd* pd = acquireChild();
  errno = 0;
  abi::ibv_mr* mr =
      lib.reg_dmabuf_mr(pd, offset, length, iova, fd, static_cast<int>(access));
  if (mr == nullptr) {
    int err = lastErrno();
    removeChild();
    fail(context_->name(), "ibv_reg_dmabuf_mr", err);
  }
  try {
    return c10::make_intrusive<MemoryRegion>(
        c10::intrusive_ptr<ProtectionDomain>::unsafe_reclaim_from_nonowning(
            this),
        mr,
        iova);
  } catch (...) {
    lib.dereg_mr(mr);
    removeChild();
    throw;
  }
}

c10::intrusive_ptr<QueuePair> ProtectionDomain::createQp(
    const c10::intrusive_ptr<CompletionQueue>& sendCq,
    const c10::intrusive_ptr<CompletionQueue>& recvCq,
    uint32_t maxSendWr,
    uint32_t maxRecvWr,
    uint32_t maxSendSge,
    uint32_t maxRecvSge,
    uint32_t maxInlineData) {
  TORCH_CHECK_VALUE(
      sendCq && recvCq, "a queue pair needs a send and a receive CQ");
  TORCH_CHECK_VALUE(
      sendCq->context() == context_ && recvCq->context() == context_,
      "the completion queues must belong to the context of the protection"
      " domain (",
      context_->name(),
      ")");
  const auto& lib = verbs();
  abi::ibv_pd* pd = acquireChild();
  abi::ibv_cq* sendHandle = nullptr;
  try {
    sendHandle = sendCq->acquireChild();
  } catch (...) {
    removeChild();
    throw;
  }
  abi::ibv_cq* recvHandle = sendHandle;
  if (recvCq != sendCq) {
    try {
      recvHandle = recvCq->acquireChild();
    } catch (...) {
      sendCq->removeChild();
      removeChild();
      throw;
    }
  }
  auto releaseChildren = [&]() {
    if (recvCq != sendCq) {
      recvCq->removeChild();
    }
    sendCq->removeChild();
    removeChild();
  };
  abi::ibv_qp_init_attr attr{};
  attr.send_cq = sendHandle;
  attr.recv_cq = recvHandle;
  attr.qp_type = abi::IBV_QPT_RC;
  attr.cap.max_send_wr = maxSendWr;
  attr.cap.max_recv_wr = maxRecvWr;
  attr.cap.max_send_sge = maxSendSge;
  attr.cap.max_recv_sge = maxRecvSge;
  attr.cap.max_inline_data = maxInlineData;
  errno = 0;
  abi::ibv_qp* qp = lib.create_qp(pd, &attr);
  if (qp == nullptr) {
    int err = lastErrno();
    releaseChildren();
    fail(context_->name(), "ibv_create_qp", err);
  }
  try {
    return c10::intrusive_ptr<QueuePair>::unsafe_steal_from_new(new QueuePair(
        c10::intrusive_ptr<ProtectionDomain>::unsafe_reclaim_from_nonowning(
            this),
        sendCq,
        recvCq,
        qp));
  } catch (...) {
    lib.destroy_qp(qp);
    releaseChildren();
    throw;
  }
}

MemoryRegion::MemoryRegion(
    c10::intrusive_ptr<ProtectionDomain> pd,
    abi::ibv_mr* mr,
    uint64_t iova)
    : pd_(std::move(pd)), iova_(iova), mr_(mr) {}

MemoryRegion::~MemoryRegion() {
  if (mr_ != nullptr) {
    errno = 0;
    int rc = verbsLib().dereg_mr(mr_);
    if (rc != 0) {
      int err = errnoOf(rc);
      LOG(WARNING) << pd_->context()->name()
                   << ": ibv_dereg_mr failed: " << c10::utils::str_error(err);
    }
    pd_->removeChild();
  }
}

bool MemoryRegion::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return mr_ == nullptr;
}

void MemoryRegion::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (mr_ == nullptr) {
    return;
  }
  errno = 0;
  int rc = verbs().dereg_mr(mr_);
  if (rc != 0) {
    fail(pd_->context()->name(), "ibv_dereg_mr", errnoOf(rc));
  }
  mr_ = nullptr;
  pd_->removeChild();
}

abi::ibv_mr* MemoryRegion::checked() {
  TORCH_CHECK(
      mr_ != nullptr, pd_->context()->name(), ": the memory region is closed");
  return mr_;
}

uint64_t MemoryRegion::addr() {
  std::lock_guard<std::mutex> lock(mutex_);
  return reinterpret_cast<uint64_t>(checked()->addr);
}

size_t MemoryRegion::length() {
  std::lock_guard<std::mutex> lock(mutex_);
  return checked()->length;
}

uint32_t MemoryRegion::lkey() {
  std::lock_guard<std::mutex> lock(mutex_);
  return checked()->lkey;
}

uint32_t MemoryRegion::rkey() {
  std::lock_guard<std::mutex> lock(mutex_);
  return checked()->rkey;
}

CompletionQueue::CompletionQueue(
    c10::intrusive_ptr<Context> context,
    abi::ibv_cq* cq)
    : context_(std::move(context)), cq_(cq) {}

CompletionQueue::~CompletionQueue() {
  if (cq_ != nullptr) {
    errno = 0;
    int rc = verbsLib().destroy_cq(cq_);
    if (rc != 0) {
      int err = errnoOf(rc);
      LOG(WARNING) << context_->name()
                   << ": ibv_destroy_cq failed: " << c10::utils::str_error(err);
    }
    context_->removeChild();
  }
}

bool CompletionQueue::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return cq_ == nullptr;
}

void CompletionQueue::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (cq_ == nullptr) {
    return;
  }
  int open = children_.load();
  TORCH_CHECK(
      open == 0,
      context_->name(),
      ": cannot close the completion queue because ",
      open,
      " queue pairs that use it are open. Close them first.");
  errno = 0;
  int rc = verbs().destroy_cq(cq_);
  if (rc != 0) {
    fail(context_->name(), "ibv_destroy_cq", errnoOf(rc));
  }
  cq_ = nullptr;
  context_->removeChild();
}

abi::ibv_cq* CompletionQueue::acquireChild() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(
      cq_ != nullptr, context_->name(), ": the completion queue is closed");
  TORCH_CHECK(
      !external_,
      context_->name(),
      ": no other queue pair can use the completion queue because its data"
      " path is owned externally");
  children_++;
  return cq_;
}

void CompletionQueue::removeChild() {
  children_--;
}

int CompletionQueue::cqe() {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(
      cq_ != nullptr, context_->name(), ": the completion queue is closed");
  return cq_->cqe;
}

std::vector<WorkCompletion> CompletionQueue::poll(int maxEntries) {
  TORCH_CHECK_VALUE(
      maxEntries > 0, "max_entries must be positive, but it is ", maxEntries);
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(
      cq_ != nullptr, context_->name(), ": the completion queue is closed");
  TORCH_CHECK(
      !external_,
      context_->name(),
      ": cannot poll the completion queue on the host because its data path"
      " is owned externally");
  int count = std::min(maxEntries, std::max(cq_->cqe, 1));
  std::vector<abi::ibv_wc> wcs(count);
  errno = 0;
  int n = cq_->context->ops.poll_cq(cq_, count, wcs.data());
  if (n < 0) {
    // Providers return negative sentinel codes (e.g. mlx5 CQ_POLL_ERR = -2),
    // not -errno, so report errno if set or EIO otherwise.
    fail(context_->name(), "ibv_poll_cq", lastErrno());
  }
  TORCH_CHECK(
      n <= count,
      context_->name(),
      ": ibv_poll_cq returned ",
      n,
      " completions, exceeding buffer capacity ",
      count);
  std::vector<WorkCompletion> out;
  out.reserve(n);
  for (int i = 0; i < n; i++) {
    const auto& w = wcs[i];
    out.push_back(
        {.wrId = w.wr_id,
         .status = w.status,
         .opcode = w.opcode,
         .vendorErr = w.vendor_err,
         .byteLen = w.byte_len,
         .immData = (w.wc_flags & kWcWithImm) ? ntohl(w.imm_data) : 0,
         .qpNum = w.qp_num,
         .wcFlags = w.wc_flags});
  }
  return out;
}

QueuePair::QueuePair(
    c10::intrusive_ptr<ProtectionDomain> pd,
    c10::intrusive_ptr<CompletionQueue> sendCq,
    c10::intrusive_ptr<CompletionQueue> recvCq,
    abi::ibv_qp* qp)
    : pd_(std::move(pd)),
      sendCq_(std::move(sendCq)),
      recvCq_(std::move(recvCq)),
      qp_(qp) {}

QueuePair::~QueuePair() {
  if (qp_ != nullptr) {
    errno = 0;
    int rc = verbsLib().destroy_qp(qp_);
    if (rc != 0) {
      int err = errnoOf(rc);
      LOG(WARNING) << deviceName()
                   << ": ibv_destroy_qp failed: " << c10::utils::str_error(err);
    }
    if (recvCq_ != sendCq_) {
      recvCq_->removeChild();
    }
    sendCq_->removeChild();
    pd_->removeChild();
  }
}

const std::string& QueuePair::deviceName() const {
  return pd_->context()->name();
}

bool QueuePair::closed() {
  std::lock_guard<std::mutex> lock(mutex_);
  return qp_ == nullptr;
}

void QueuePair::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (qp_ == nullptr) {
    return;
  }
  TORCH_CHECK(
      !held_,
      deviceName(),
      ": cannot close the queue pair because code outside this library holds"
      " its data path. Release it first.");
  errno = 0;
  int rc = verbs().destroy_qp(qp_);
  if (rc != 0) {
    fail(deviceName(), "ibv_destroy_qp", errnoOf(rc));
  }
  qp_ = nullptr;
  if (recvCq_ != sendCq_) {
    recvCq_->removeChild();
  }
  sendCq_->removeChild();
  pd_->removeChild();
}

abi::ibv_qp* QueuePair::checked() {
  TORCH_CHECK(qp_ != nullptr, deviceName(), ": the queue pair is closed");
  return qp_;
}

uint32_t QueuePair::qpNum() {
  std::lock_guard<std::mutex> lock(mutex_);
  return checked()->qp_num;
}

int QueuePair::state() {
  std::lock_guard<std::mutex> lock(mutex_);
  abi::ibv_qp_attr attr{};
  abi::ibv_qp_init_attr init{};
  errno = 0;
  int rc = verbs().query_qp(checked(), &attr, abi::IBV_QP_STATE, &init);
  if (rc != 0) {
    fail(deviceName(), "ibv_query_qp", errnoOf(rc));
  }
  return attr.qp_state;
}

QPInfo QueuePair::localInfo(uint8_t port, int gidIndex, uint32_t psn) {
  TORCH_CHECK_VALUE(port >= 1, "port must be 1 or more");
  TORCH_CHECK_VALUE(gidIndex >= 0, "gid index must not be negative");
  TORCH_CHECK_VALUE(psn <= 0xFFFFFF, "psn must be a 24-bit value");
  std::lock_guard<std::mutex> lock(mutex_);
  uint32_t qpNum = checked()->qp_num;
  auto& context = pd_->context();
  PortAttr attr = context->queryPort(port);
  TORCH_CHECK(
      attr.activeMtu >= 1 && attr.activeMtu <= 5,
      deviceName(),
      ": port ",
      static_cast<int>(port),
      " has invalid active_mtu ",
      attr.activeMtu);
  QPInfo info{};
  info.qpNum = qpNum;
  info.psn = psn;
  info.lid = attr.lid;
  info.gid = context->queryGid(port, gidIndex);
  info.port = port;
  info.mtu = static_cast<uint8_t>(attr.activeMtu);
  return info;
}

void QueuePair::modifyLocked(
    abi::ibv_qp_attr& attr,
    int mask,
    const char* step) {
  errno = 0;
  int rc = verbs().modify_qp(checked(), &attr, mask);
  if (rc != 0) {
    int err = errnoOf(rc);
    fail(deviceName(), std::string("ibv_modify_qp (") + step + ")", err);
  }
}

void QueuePair::toInit(uint8_t port, unsigned int access, uint16_t pkeyIndex) {
  TORCH_CHECK_VALUE(port >= 1, "port must be 1 or more");
  abi::ibv_qp_attr attr{};
  attr.qp_state = abi::IBV_QPS_INIT;
  attr.pkey_index = pkeyIndex;
  attr.port_num = port;
  attr.qp_access_flags = access;
  std::lock_guard<std::mutex> lock(mutex_);
  modifyLocked(
      attr,
      abi::IBV_QP_STATE | abi::IBV_QP_PKEY_INDEX | abi::IBV_QP_PORT |
          abi::IBV_QP_ACCESS_FLAGS,
      "INIT");
  port_ = port;
}

void QueuePair::toRtr(
    const QPInfo& remote,
    uint8_t sgidIndex,
    std::optional<int> mtu,
    uint8_t hopLimit,
    uint8_t trafficClass,
    std::optional<uint8_t> maxDestRdAtomic,
    uint8_t minRnrTimer,
    uint8_t sl) {
  if (mtu) {
    TORCH_CHECK_VALUE(
        *mtu >= 1 && *mtu <= 5,
        "mtu must be an ibv_mtu value from 1 to 5, but it is ",
        *mtu);
  }
  TORCH_CHECK_VALUE(
      minRnrTimer <= 31,
      "min_rnr_timer must be a 5-bit value (0 to 31), but it is ",
      static_cast<int>(minRnrTimer));
  TORCH_CHECK_VALUE(
      sl <= 15,
      "sl must be a 4-bit value (0 to 15), but it is ",
      static_cast<int>(sl));
  std::lock_guard<std::mutex> lock(mutex_);
  checked();
  uint8_t port = port_;
  auto& context = pd_->context();
  int pathMtu = mtu
      ? *mtu
      : std::min<int>(context->queryPort(port).activeMtu, remote.mtu);
  TORCH_CHECK_VALUE(
      pathMtu >= 1 && pathMtu <= 5,
      "mtu must be an ibv_mtu value from 1 to 5, but it is ",
      pathMtu);
  abi::ibv_qp_attr attr{};
  attr.qp_state = abi::IBV_QPS_RTR;
  attr.path_mtu = pathMtu;
  attr.dest_qp_num = remote.qpNum;
  attr.rq_psn = remote.psn;
  attr.max_dest_rd_atomic = maxDestRdAtomic
      ? *maxDestRdAtomic
      : static_cast<uint8_t>(
            std::clamp(context->queryDevice().maxQpRdAtom, 0, 255));
  attr.min_rnr_timer = minRnrTimer;
  attr.ah_attr.is_global = 1;
  std::memcpy(attr.ah_attr.grh.dgid.raw, remote.gid.data(), 16);
  attr.ah_attr.grh.sgid_index = sgidIndex;
  attr.ah_attr.grh.hop_limit = hopLimit;
  attr.ah_attr.grh.traffic_class = trafficClass;
  attr.ah_attr.dlid = remote.lid;
  attr.ah_attr.sl = sl;
  attr.ah_attr.port_num = port;
  modifyLocked(
      attr,
      abi::IBV_QP_STATE | abi::IBV_QP_AV | abi::IBV_QP_PATH_MTU |
          abi::IBV_QP_DEST_QPN | abi::IBV_QP_RQ_PSN |
          abi::IBV_QP_MAX_DEST_RD_ATOMIC | abi::IBV_QP_MIN_RNR_TIMER,
      "RTR");
}

void QueuePair::toRts(
    uint32_t psn,
    uint8_t timeout,
    uint8_t retryCnt,
    uint8_t rnrRetry,
    std::optional<uint8_t> maxRdAtomic) {
  TORCH_CHECK_VALUE(psn <= 0xFFFFFF, "psn must be a 24-bit value");
  TORCH_CHECK_VALUE(
      timeout <= 31,
      "timeout must be a 5-bit value (0 to 31), but it is ",
      static_cast<int>(timeout));
  TORCH_CHECK_VALUE(
      retryCnt <= 7,
      "retry_cnt must be a 3-bit value (0 to 7), but it is ",
      static_cast<int>(retryCnt));
  TORCH_CHECK_VALUE(
      rnrRetry <= 7,
      "rnr_retry must be a 3-bit value (0 to 7), but it is ",
      static_cast<int>(rnrRetry));
  std::lock_guard<std::mutex> lock(mutex_);
  checked();
  abi::ibv_qp_attr attr{};
  attr.qp_state = abi::IBV_QPS_RTS;
  attr.sq_psn = psn;
  attr.timeout = timeout;
  attr.retry_cnt = retryCnt;
  attr.rnr_retry = rnrRetry;
  attr.max_rd_atomic = maxRdAtomic
      ? *maxRdAtomic
      : static_cast<uint8_t>(
            std::clamp(pd_->context()->queryDevice().maxQpInitRdAtom, 0, 255));
  modifyLocked(
      attr,
      abi::IBV_QP_STATE | abi::IBV_QP_SQ_PSN | abi::IBV_QP_TIMEOUT |
          abi::IBV_QP_RETRY_CNT | abi::IBV_QP_RNR_RETRY |
          abi::IBV_QP_MAX_QP_RD_ATOMIC,
      "RTS");
}

void QueuePair::postSend(abi::ibv_send_wr& wr) {
  std::lock_guard<std::mutex> lock(mutex_);
  abi::ibv_qp* qp = checked();
  TORCH_CHECK(
      !external_,
      deviceName(),
      ": cannot post on the host because the data path of the queue pair is"
      " owned externally");
  sendCq_->hostUsed_ = true;
  abi::ibv_send_wr* bad = nullptr;
  errno = 0;
  int rc = qp->context->ops.post_send(qp, &wr, &bad);
  if (rc != 0) {
    fail(deviceName(), "ibv_post_send", errnoOf(rc));
  }
}

void QueuePair::postWrite(
    uint64_t wrId,
    uint64_t localAddr,
    uint32_t length,
    uint32_t lkey,
    uint64_t remoteAddr,
    uint32_t rkey,
    std::optional<uint32_t> imm,
    bool signaled) {
  abi::ibv_sge sge{.addr = localAddr, .length = length, .lkey = lkey};
  abi::ibv_send_wr wr{};
  wr.wr_id = wrId;
  wr.sg_list = length > 0 ? &sge : nullptr;
  wr.num_sge = length > 0 ? 1 : 0;
  wr.opcode = imm ? abi::IBV_WR_RDMA_WRITE_WITH_IMM : abi::IBV_WR_RDMA_WRITE;
  wr.send_flags = signaled ? abi::IBV_SEND_SIGNALED : 0;
  wr.imm_data = imm ? htonl(*imm) : 0;
  wr.wr.rdma.remote_addr = remoteAddr;
  wr.wr.rdma.rkey = rkey;
  postSend(wr);
}

void QueuePair::postRead(
    uint64_t wrId,
    uint64_t localAddr,
    uint32_t length,
    uint32_t lkey,
    uint64_t remoteAddr,
    uint32_t rkey,
    bool signaled) {
  TORCH_CHECK_VALUE(length > 0, "an RDMA read must have a positive length");
  abi::ibv_sge sge{.addr = localAddr, .length = length, .lkey = lkey};
  abi::ibv_send_wr wr{};
  wr.wr_id = wrId;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = abi::IBV_WR_RDMA_READ;
  wr.send_flags = signaled ? abi::IBV_SEND_SIGNALED : 0;
  wr.wr.rdma.remote_addr = remoteAddr;
  wr.wr.rdma.rkey = rkey;
  postSend(wr);
}

void QueuePair::postFetchAdd(
    uint64_t wrId,
    uint64_t localAddr,
    uint32_t lkey,
    uint64_t remoteAddr,
    uint32_t rkey,
    uint64_t add,
    bool signaled) {
  TORCH_CHECK_VALUE(
      remoteAddr % 8 == 0,
      "the remote address of an atomic must be 8-byte aligned");
  abi::ibv_sge sge{.addr = localAddr, .length = 8, .lkey = lkey};
  abi::ibv_send_wr wr{};
  wr.wr_id = wrId;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = abi::IBV_WR_ATOMIC_FETCH_AND_ADD;
  wr.send_flags = signaled ? abi::IBV_SEND_SIGNALED : 0;
  wr.wr.atomic.remote_addr = remoteAddr;
  wr.wr.atomic.compare_add = add;
  wr.wr.atomic.rkey = rkey;
  postSend(wr);
}

void QueuePair::postRecv(
    uint64_t wrId,
    uint64_t addr,
    uint32_t length,
    uint32_t lkey) {
  std::lock_guard<std::mutex> lock(mutex_);
  abi::ibv_qp* qp = checked();
  TORCH_CHECK(
      !external_,
      deviceName(),
      ": cannot post on the host because the data path of the queue pair is"
      " owned externally");
  recvCq_->hostUsed_ = true;
  abi::ibv_sge sge{.addr = addr, .length = length, .lkey = lkey};
  abi::ibv_recv_wr wr{};
  wr.wr_id = wrId;
  wr.sg_list = length > 0 ? &sge : nullptr;
  wr.num_sge = length > 0 ? 1 : 0;
  abi::ibv_recv_wr* bad = nullptr;
  errno = 0;
  int rc = qp->context->ops.post_recv(qp, &wr, &bad);
  if (rc != 0) {
    fail(deviceName(), "ibv_post_recv", errnoOf(rc));
  }
}

QueuePair::DataPathGuard::~DataPathGuard() {
  release();
}

QueuePair::DataPathGuard::DataPathGuard(DataPathGuard&& other) noexcept
    : qp_(std::exchange(other.qp_, {})) {}

QueuePair::DataPathGuard& QueuePair::DataPathGuard::operator=(
    DataPathGuard&& other) noexcept {
  if (this != &other) {
    release();
    qp_ = std::exchange(other.qp_, {});
  }
  return *this;
}

void QueuePair::DataPathGuard::release() {
  if (auto qp = std::exchange(qp_, {})) {
    qp->releaseDataPath();
  }
}

QueuePair::DataPathGuard QueuePair::takeDataPath(const DataPathInit& init) {
  std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
  std::unique_lock<std::mutex> sendLock(sendCq_->mutex_, std::defer_lock);
  std::unique_lock<std::mutex> recvLock(recvCq_->mutex_, std::defer_lock);
  if (sendCq_ == recvCq_) {
    std::lock(lock, sendLock);
  } else {
    std::lock(lock, sendLock, recvLock);
  }
  abi::ibv_qp* qp = checked();
  TORCH_CHECK(
      !external_,
      deviceName(),
      ": the data path of the queue pair was taken before. It can be taken"
      " only once.");
  // The queue pair is registered once on each distinct completion queue.
  bool exclusive = sendCq_->children_ == 1 && recvCq_->children_ == 1;
  TORCH_CHECK(
      exclusive,
      deviceName(),
      ": cannot take the data path of the queue pair because another queue"
      " pair uses one of its completion queues");
  TORCH_CHECK(
      !sendCq_->hostUsed_ && !recvCq_->hostUsed_,
      deviceName(),
      ": cannot take the data path of the queue pair because the host posted"
      " work requests that complete on its completion queues");
  init(qp, sendCq_->cq_, recvCq_->cq_);
  external_ = true;
  held_ = true;
  sendCq_->external_ = true;
  recvCq_->external_ = true;
  return DataPathGuard(
      c10::intrusive_ptr<QueuePair>::unsafe_reclaim_from_nonowning(this));
}

void QueuePair::releaseDataPath() {
  std::lock_guard<std::mutex> lock(mutex_);
  held_ = false;
}

} // namespace torch::distributed::ibverbs
