#include <torch/csrc/distributed/ibverbs/IbVerbs.h>

#if defined(__linux__) && defined(__GLIBC__)
#include <dlfcn.h>
#endif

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

} // namespace torch::distributed::ibverbs
