#include <torch/csrc/distributed/rdma/rdma.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/rdma/Verbs.h>
#include <torch/csrc/distributed/rdma/mlx5/Mlx5.h>
#include <torch/csrc/utils/pybind.h>

#include <cstring>

namespace torch::distributed::rdma {

// pybind11 holder that releases the GIL before dropping its shared_ptr,
// including for types deriving from std::enable_shared_from_this.
template <typename T>
class SharedPtrNoGilDestructor {
 public:
  using element_type = T;

  SharedPtrNoGilDestructor() = default;
  SharedPtrNoGilDestructor(const SharedPtrNoGilDestructor&) = default;
  SharedPtrNoGilDestructor(SharedPtrNoGilDestructor&&) noexcept = default;
  SharedPtrNoGilDestructor& operator=(const SharedPtrNoGilDestructor&) =
      default;
  SharedPtrNoGilDestructor& operator=(SharedPtrNoGilDestructor&&) noexcept =
      default;
  /* implicit */ SharedPtrNoGilDestructor(std::shared_ptr<T> impl)
      : impl_(std::move(impl)) {}
  explicit SharedPtrNoGilDestructor(T* raw) : impl_(raw) {}
  // NOLINTNEXTLINE(bugprone-exception-escape)
  ~SharedPtrNoGilDestructor() {
    if (impl_) {
      if (Py_IsInitialized() && PyGILState_Check()) {
        py::gil_scoped_release release;
        impl_.reset();
      } else {
        impl_.reset();
      }
    }
  }

  T& operator*() const noexcept {
    return *impl_;
  }
  T* operator->() const noexcept {
    return impl_.get();
  }
  T* get() const noexcept {
    return impl_.get();
  }
  const std::shared_ptr<T>& shared() const noexcept {
    return impl_;
  }
  explicit operator bool() const noexcept {
    return static_cast<bool>(impl_);
  }

 private:
  std::shared_ptr<T> impl_;
};

} // namespace torch::distributed::rdma

PYBIND11_DECLARE_HOLDER_TYPE(
    T,
    torch::distributed::rdma::SharedPtrNoGilDestructor<T>,
    false)

namespace torch::distributed::rdma {

namespace {

using NoGil = py::call_guard<py::gil_scoped_release>;

constexpr unsigned int kLocalWrite = 1 << 0;
constexpr unsigned int kRemoteWrite = 1 << 1;
constexpr unsigned int kRemoteRead = 1 << 2;
constexpr unsigned int kRemoteAtomic = 1 << 3;
constexpr unsigned int kRelaxedOrdering = abi::IBV_ACCESS_RELAXED_ORDERING;
constexpr unsigned int kQpAccess =
    kLocalWrite | kRemoteWrite | kRemoteRead | kRemoteAtomic;
// Without relaxed ordering, NIC writes into GPU memory on GB200 can stall
// behind each other and overflow the RoCE receive buffer.
constexpr unsigned int kMrAccess = kQpAccess | kRelaxedOrdering;

py::handle rdmaErrorType;

py::bytes gidBytes(const Gid& gid) {
  return py::bytes(reinterpret_cast<const char*>(gid.data()), gid.size());
}

Gid toGid(const std::string& raw) {
  TORCH_CHECK_VALUE(
      raw.size() == 16, "gid must have 16 bytes, but it has ", raw.size());
  Gid gid;
  std::memcpy(gid.data(), raw.data(), gid.size());
  return gid;
}

QPInfo makeQpInfo(
    uint32_t qpNum,
    uint32_t psn,
    uint16_t lid,
    const std::string& gid,
    uint8_t port,
    uint8_t mtu) {
  QPInfo::validate(qpNum, psn, port, mtu);
  return QPInfo{qpNum, psn, lid, toGid(gid), port, mtu};
}

template <typename Field>
auto queueField(Field field) {
  return [field](mlx5::ExportedQueue& q) { return q.info().*field; };
}

void initMlx5(py::module& torch_C) {
  auto m = torch_C.def_submodule(
      "_distributed_rdma_mlx5", "mlx5 direct verbs bindings");
  m.def("is_available", &mlx5::isAvailable)
      .def("unavailable_reason", &mlx5::unavailableReason)
      .def("is_supported", &mlx5::isSupported, py::arg("ctx"), NoGil())
      .def(
          "export_queue",
          [](const SharedPtrNoGilDestructor<QueuePair>& qp) {
            return SharedPtrNoGilDestructor<mlx5::ExportedQueue>(
                mlx5::exportQueue(qp.shared()));
          },
          py::arg("qp"),
          NoGil());

  py::class_<mlx5::CqInfo>(m, "CqInfo")
      .def_readonly("buf", &mlx5::CqInfo::buf)
      .def_readonly("dbrec", &mlx5::CqInfo::dbrec)
      .def_readonly("cqe_cnt", &mlx5::CqInfo::cqeCnt)
      .def_readonly("cqe_size", &mlx5::CqInfo::cqeSize)
      .def_readonly("cqn", &mlx5::CqInfo::cqn)
      .def(
          "__eq__",
          [](const mlx5::CqInfo& a, const mlx5::CqInfo& b) {
            return a.buf == b.buf && a.dbrec == b.dbrec &&
                a.cqeCnt == b.cqeCnt && a.cqeSize == b.cqeSize &&
                a.cqn == b.cqn;
          },
          py::is_operator())
      .def(
          "__hash__",
          [](const mlx5::CqInfo& c) {
            return py::hash(
                py::make_tuple(c.buf, c.dbrec, c.cqeCnt, c.cqeSize, c.cqn));
          })
      .def("__repr__", [](const mlx5::CqInfo& c) {
        return "CqInfo(cqn=" + std::to_string(c.cqn) +
            ", cqe_cnt=" + std::to_string(c.cqeCnt) +
            ", cqe_size=" + std::to_string(c.cqeSize) + ")";
      });

  using mlx5::QueueInfo;
  py::class_<
      mlx5::ExportedQueue,
      SharedPtrNoGilDestructor<mlx5::ExportedQueue>>(m, "ExportedQueue")
      .def_property_readonly("closed", &mlx5::ExportedQueue::closed)
      .def("close", &mlx5::ExportedQueue::close, NoGil())
      .def("__enter__", [](py::object self) { return self; })
      .def(
          "__exit__",
          [](mlx5::ExportedQueue& q, const py::args&) {
            py::gil_scoped_release release;
            q.close();
          })
      .def_property_readonly("qpn", queueField(&QueueInfo::qpn))
      .def_property_readonly("sq_buf", queueField(&QueueInfo::sqBuf))
      .def_property_readonly("sq_wqe_cnt", queueField(&QueueInfo::sqWqeCnt))
      .def_property_readonly("sq_stride", queueField(&QueueInfo::sqStride))
      .def_property_readonly("rq_buf", queueField(&QueueInfo::rqBuf))
      .def_property_readonly("rq_wqe_cnt", queueField(&QueueInfo::rqWqeCnt))
      .def_property_readonly("rq_stride", queueField(&QueueInfo::rqStride))
      .def_property_readonly("sq_dbrec", queueField(&QueueInfo::sqDbrec))
      .def_property_readonly("rq_dbrec", queueField(&QueueInfo::rqDbrec))
      .def_property_readonly("bf_reg", queueField(&QueueInfo::bfReg))
      .def_property_readonly("bf_size", queueField(&QueueInfo::bfSize))
      .def_property_readonly("send_cq", queueField(&QueueInfo::sendCq))
      .def_property_readonly("recv_cq", queueField(&QueueInfo::recvCq))
      .def("__repr__", [](mlx5::ExportedQueue& q) {
        if (q.closed()) {
          return std::string("ExportedQueue(closed)");
        }
        const QueueInfo& i = q.info();
        return "ExportedQueue(qpn=" + std::to_string(i.qpn) +
            ", sq_wqe_cnt=" + std::to_string(i.sqWqeCnt) +
            ", rq_wqe_cnt=" + std::to_string(i.rqWqeCnt) +
            ", bf_size=" + std::to_string(i.bfSize) + ")";
      });
}

PyObject* rdma_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  static bool initialized = false;
  if (initialized) {
    Py_RETURN_TRUE;
  }
  auto torch_C = py::module::import("torch._C");
  auto m = torch_C.def_submodule("_distributed_rdma", "RDMA verbs bindings");

  // OSError comes first, so that its constructor sets errno.
  py::tuple bases = py::make_tuple(
      py::handle(PyExc_OSError), py::handle(THPException_DistNetworkError));
  PyObject* exc = PyErr_NewException(
      "torch._C._distributed_rdma.RdmaError", bases.ptr(), nullptr);
  TORCH_CHECK_PYTHON(exc);
  rdmaErrorType = exc;
  m.attr("RdmaError") = rdmaErrorType;
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) {
        std::rethrow_exception(p);
      }
    } catch (const RdmaError& e) {
      py::object args = py::make_tuple(e.errnum(), e.what_without_backtrace());
      PyErr_SetObject(rdmaErrorType.ptr(), args.ptr());
    }
  });

  m.attr("DEFAULT_QP_ACCESS") = kQpAccess;
  m.attr("DEFAULT_MR_ACCESS") = kMrAccess;

  m.def("is_available", &isAvailable)
      .def("unavailable_reason", &unavailableReason)
      .def("has_dmabuf", &hasDmabuf)
      .def("get_device_list", &getDeviceList, NoGil())
      .def(
          "open_device",
          [](const std::string& name) {
            return SharedPtrNoGilDestructor<Context>(Context::open(name));
          },
          py::arg("name"),
          NoGil());

  py::class_<DeviceInfo>(m, "Device")
      .def_readonly("name", &DeviceInfo::name)
      .def_readonly("guid", &DeviceInfo::guid)
      .def(
          "open",
          [](const DeviceInfo& d) {
            return SharedPtrNoGilDestructor<Context>(Context::open(d.name));
          },
          NoGil())
      .def("__repr__", [](const DeviceInfo& d) {
        return "Device(name='" + d.name + "')";
      });

  py::class_<PortAttr>(m, "PortAttr")
      .def_readonly("state", &PortAttr::state)
      .def_readonly("max_mtu", &PortAttr::maxMtu)
      .def_readonly("active_mtu", &PortAttr::activeMtu)
      .def_readonly("gid_tbl_len", &PortAttr::gidTblLen)
      .def_readonly("port_cap_flags", &PortAttr::portCapFlags)
      .def_readonly("max_msg_sz", &PortAttr::maxMsgSz)
      .def_readonly("lid", &PortAttr::lid)
      .def_readonly("active_width", &PortAttr::activeWidth)
      .def_readonly("active_speed", &PortAttr::activeSpeed)
      .def_readonly("phys_state", &PortAttr::physState)
      .def_readonly("link_layer", &PortAttr::linkLayer);

  py::class_<DeviceAttr>(m, "DeviceAttr")
      .def_readonly("fw_ver", &DeviceAttr::fwVer)
      .def_readonly("node_guid", &DeviceAttr::nodeGuid)
      .def_readonly("vendor_id", &DeviceAttr::vendorId)
      .def_readonly("vendor_part_id", &DeviceAttr::vendorPartId)
      .def_readonly("hw_ver", &DeviceAttr::hwVer)
      .def_readonly("max_qp", &DeviceAttr::maxQp)
      .def_readonly("max_qp_wr", &DeviceAttr::maxQpWr)
      .def_readonly("max_sge", &DeviceAttr::maxSge)
      .def_readonly("max_cq", &DeviceAttr::maxCq)
      .def_readonly("max_cqe", &DeviceAttr::maxCqe)
      .def_readonly("max_mr", &DeviceAttr::maxMr)
      .def_readonly("max_mr_size", &DeviceAttr::maxMrSize)
      .def_readonly("max_pd", &DeviceAttr::maxPd)
      .def_readonly("max_qp_rd_atom", &DeviceAttr::maxQpRdAtom)
      .def_readonly("max_qp_init_rd_atom", &DeviceAttr::maxQpInitRdAtom)
      .def_readonly("atomic_cap", &DeviceAttr::atomicCap)
      .def_readonly("phys_port_cnt", &DeviceAttr::physPortCnt);

  py::class_<QPInfo>(m, "QPInfo")
      .def(
          py::init(&makeQpInfo),
          py::arg("qp_num"),
          py::arg("psn"),
          py::arg("lid"),
          py::arg("gid"),
          py::arg("port"),
          py::arg("mtu"))
      .def_readonly("qp_num", &QPInfo::qpNum)
      .def_readonly("psn", &QPInfo::psn)
      .def_readonly("lid", &QPInfo::lid)
      .def_property_readonly(
          "gid", [](const QPInfo& i) { return gidBytes(i.gid); })
      .def_readonly("port", &QPInfo::port)
      .def_readonly("mtu", &QPInfo::mtu)
      .def("to_bytes", [](const QPInfo& i) { return py::bytes(i.toBytes()); })
      .def_static(
          "from_bytes",
          [](const py::bytes& data) { return QPInfo::fromBytes(data); },
          py::arg("data"))
      .def(
          "__eq__",
          [](const QPInfo& a, const QPInfo& b) {
            return a.qpNum == b.qpNum && a.psn == b.psn && a.lid == b.lid &&
                a.gid == b.gid && a.port == b.port && a.mtu == b.mtu;
          },
          py::is_operator())
      .def(
          "__hash__",
          [](const QPInfo& i) { return py::hash(py::bytes(i.toBytes())); })
      .def("__repr__", [](const QPInfo& i) {
        return "QPInfo(qp_num=" + std::to_string(i.qpNum) +
            ", psn=" + std::to_string(i.psn) +
            ", lid=" + std::to_string(i.lid) +
            ", port=" + std::to_string(i.port) +
            ", mtu=" + std::to_string(i.mtu) + ")";
      });

  py::class_<WorkCompletion>(m, "WorkCompletion")
      .def_readonly("wr_id", &WorkCompletion::wrId)
      .def_readonly("status", &WorkCompletion::status)
      .def_readonly("opcode", &WorkCompletion::opcode)
      .def_readonly("vendor_err", &WorkCompletion::vendorErr)
      .def_readonly("byte_len", &WorkCompletion::byteLen)
      .def_readonly("imm_data", &WorkCompletion::immData)
      .def_readonly("qp_num", &WorkCompletion::qpNum)
      .def_readonly("wc_flags", &WorkCompletion::wcFlags)
      .def_property_readonly("status_str", &WorkCompletion::statusStr)
      .def("__repr__", [](const WorkCompletion& w) {
        return "WorkCompletion(wr_id=" + std::to_string(w.wrId) +
            ", status=" + std::to_string(w.status) +
            ", opcode=" + std::to_string(w.opcode) +
            ", byte_len=" + std::to_string(w.byteLen) + ")";
      });

  py::class_<Context, SharedPtrNoGilDestructor<Context>>(m, "Context")
      .def_property_readonly("name", &Context::name)
      .def_property_readonly("closed", &Context::closed)
      .def("close", &Context::close, NoGil())
      .def("query_port", &Context::queryPort, py::arg("port"), NoGil())
      .def(
          "query_gid",
          [](Context& c, uint8_t port, int index) {
            Gid gid;
            {
              py::gil_scoped_release release;
              gid = c.queryGid(port, index);
            }
            return gidBytes(gid);
          },
          py::arg("port"),
          py::arg("index"))
      .def("query_device", &Context::queryDevice, NoGil())
      .def(
          "alloc_pd",
          [](Context& c) {
            return SharedPtrNoGilDestructor<ProtectionDomain>(c.allocPd());
          },
          NoGil())
      .def(
          "create_cq",
          [](Context& c, int cqe) {
            return SharedPtrNoGilDestructor<CompletionQueue>(c.createCq(cqe));
          },
          py::arg("cqe"),
          NoGil())
      .def("__enter__", [](py::object self) { return self; })
      .def(
          "__exit__",
          [](Context& c, py::args) {
            py::gil_scoped_release release;
            c.close();
          })
      .def("__repr__", [](Context& c) {
        return "Context(name='" + c.name() + "')";
      });

  py::class_<ProtectionDomain, SharedPtrNoGilDestructor<ProtectionDomain>>(
      m, "ProtectionDomain")
      .def_property_readonly(
          "context",
          [](const ProtectionDomain& pd) {
            return SharedPtrNoGilDestructor<Context>(pd.context());
          })
      .def_property_readonly("closed", &ProtectionDomain::closed)
      .def("close", &ProtectionDomain::close, NoGil())
      .def(
          "reg_mr",
          [](ProtectionDomain& pd,
             uint64_t addr,
             size_t length,
             unsigned int access) {
            return SharedPtrNoGilDestructor<MemoryRegion>(
                pd.regMr(addr, length, access));
          },
          py::arg("addr"),
          py::arg("length"),
          py::arg("access") = kMrAccess,
          NoGil())
      .def(
          "reg_dmabuf_mr",
          [](ProtectionDomain& pd,
             uint64_t offset,
             size_t length,
             uint64_t iova,
             int fd,
             unsigned int access) {
            return SharedPtrNoGilDestructor<MemoryRegion>(
                pd.regDmabufMr(offset, length, iova, fd, access));
          },
          py::arg("offset"),
          py::arg("length"),
          py::arg("iova"),
          py::arg("fd"),
          py::arg("access") = kMrAccess,
          NoGil())
      .def(
          "create_qp",
          [](ProtectionDomain& pd,
             const SharedPtrNoGilDestructor<CompletionQueue>& sendCq,
             const SharedPtrNoGilDestructor<CompletionQueue>& recvCq,
             uint32_t maxSendWr,
             uint32_t maxRecvWr,
             uint32_t maxSendSge,
             uint32_t maxRecvSge,
             uint32_t maxInlineData) {
            return SharedPtrNoGilDestructor<QueuePair>(pd.createQp(
                sendCq.shared(),
                recvCq.shared(),
                maxSendWr,
                maxRecvWr,
                maxSendSge,
                maxRecvSge,
                maxInlineData));
          },
          py::arg("send_cq"),
          py::arg("recv_cq"),
          py::arg("max_send_wr") = 256,
          py::arg("max_recv_wr") = 256,
          py::arg("max_send_sge") = 1,
          py::arg("max_recv_sge") = 1,
          py::arg("max_inline_data") = 0,
          NoGil())
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](ProtectionDomain& pd, py::args) {
        py::gil_scoped_release release;
        pd.close();
      });

  py::class_<MemoryRegion, SharedPtrNoGilDestructor<MemoryRegion>>(
      m, "MemoryRegion")
      .def_property_readonly("closed", &MemoryRegion::closed)
      .def("close", &MemoryRegion::close, NoGil())
      .def_property_readonly("iova", &MemoryRegion::iova)
      .def_property_readonly("addr", &MemoryRegion::addr)
      .def_property_readonly("length", &MemoryRegion::length)
      .def_property_readonly("lkey", &MemoryRegion::lkey)
      .def_property_readonly("rkey", &MemoryRegion::rkey)
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](MemoryRegion& mr, py::args) {
        py::gil_scoped_release release;
        mr.close();
      });

  py::class_<CompletionQueue, SharedPtrNoGilDestructor<CompletionQueue>>(
      m, "CompletionQueue")
      .def_property_readonly("closed", &CompletionQueue::closed)
      .def("close", &CompletionQueue::close, NoGil())
      .def_property_readonly("cqe", &CompletionQueue::cqe)
      .def("poll", &CompletionQueue::poll, py::arg("max_entries") = 16, NoGil())
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](CompletionQueue& cq, py::args) {
        py::gil_scoped_release release;
        cq.close();
      });

  py::class_<QueuePair, SharedPtrNoGilDestructor<QueuePair>>(m, "QueuePair")
      .def_property_readonly("closed", &QueuePair::closed)
      .def("close", &QueuePair::close, NoGil())
      .def_property_readonly("qp_num", &QueuePair::qpNum)
      .def_property_readonly(
          "state", py::cpp_function(&QueuePair::state, NoGil()))
      .def(
          "local_info",
          &QueuePair::localInfo,
          py::arg("port"),
          py::arg("gid_index"),
          py::arg("psn") = 0,
          NoGil())
      .def(
          "to_init",
          &QueuePair::toInit,
          py::arg("port") = 1,
          py::arg("access") = kQpAccess,
          py::arg("pkey_index") = 0,
          NoGil())
      .def(
          "to_rtr",
          &QueuePair::toRtr,
          py::arg("remote"),
          py::arg("sgid_index"),
          py::arg("mtu") = std::nullopt,
          py::arg("hop_limit") = 255,
          py::arg("traffic_class") = 0,
          py::arg("max_dest_rd_atomic") = std::nullopt,
          py::arg("min_rnr_timer") = 12,
          py::arg("sl") = 0,
          NoGil())
      .def(
          "to_rts",
          &QueuePair::toRts,
          py::arg("psn") = 0,
          py::arg("timeout") = 14,
          py::arg("retry_cnt") = 7,
          py::arg("rnr_retry") = 7,
          py::arg("max_rd_atomic") = std::nullopt,
          NoGil())
      .def(
          "post_write",
          &QueuePair::postWrite,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("length"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::arg("imm") = std::nullopt,
          py::arg("signaled") = true,
          NoGil())
      .def(
          "post_read",
          &QueuePair::postRead,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("length"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::arg("signaled") = true,
          NoGil())
      .def(
          "post_fetch_add",
          &QueuePair::postFetchAdd,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::arg("add"),
          py::arg("signaled") = true,
          NoGil())
      .def(
          "post_recv",
          &QueuePair::postRecv,
          py::arg("wr_id"),
          py::arg("addr") = 0,
          py::arg("length") = 0,
          py::arg("lkey") = 0,
          NoGil())
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](QueuePair& qp, py::args) {
        py::gil_scoped_release release;
        qp.close();
      });

  initMlx5(torch_C);
  initialized = true;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*)
PyMethodDef methods[] = {
    {"_rdma_init", rdma_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::rdma
