#include <torch/csrc/distributed/ibverbs/python_ibverbs.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/c10d/py/IntrusivePtrNoGilDestructor.hpp>
#include <torch/csrc/distributed/ibverbs/IbVerbs.h>
#include <torch/csrc/distributed/ibverbs/mlx5/Mlx5.h>
#include <torch/csrc/utils/pybind.h>

#include <initializer_list>
#include <type_traits>
#include <utility>

#include <cstring>

namespace torch::distributed::ibverbs {

namespace {

using torch::distributed::c10d::IntrusivePtrNoGilDestructor;
using NoGil = py::call_guard<py::gil_scoped_release>;
template <typename T>
c10::intrusive_ptr<T> toIntrusive(
    const IntrusivePtrNoGilDestructor<T>& holder) {
  return holder
      ? c10::intrusive_ptr<T>::unsafe_reclaim_from_nonowning(holder.get())
      : c10::intrusive_ptr<T>{};
}

constexpr unsigned int kQpAccess = abi::IBV_ACCESS_LOCAL_WRITE |
    abi::IBV_ACCESS_REMOTE_WRITE | abi::IBV_ACCESS_REMOTE_READ |
    abi::IBV_ACCESS_REMOTE_ATOMIC;
// Without relaxed ordering, NIC writes into GPU memory on GB200 can stall
// behind each other and overflow the RoCE receive buffer.
constexpr unsigned int kMrAccess = kQpAccess | abi::IBV_ACCESS_RELAXED_ORDERING;

py::handle ibverbsErrorType;

py::bytes gidBytes(const Gid& gid) {
  return py::bytes(reinterpret_cast<const char*>(gid.data()), gid.size());
}

template <typename EnumT>
py::object bindEnum(
    py::module_& m,
    const char* baseName,
    const char* name,
    const char* doc,
    std::initializer_list<std::pair<const char*, EnumT>> entries) {
  auto enumBase = py::module_::import("enum").attr(baseName);
  py::list members;
  for (const auto& [entryName, value] : entries) {
    members.append(py::make_tuple(
        entryName, static_cast<std::underlying_type_t<EnumT>>(value)));
  }
  py::object pyEnum = enumBase(name, members);
  pyEnum.attr("__module__") = m.attr("__name__");
  pyEnum.attr("__doc__") = doc;
  m.attr(name) = pyEnum;
  return pyEnum;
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
    const py::bytes& gid,
    uint8_t port,
    uint8_t mtu) {
  QPInfo::validate(qpNum, psn, port, mtu);
  return QPInfo{
      .qpNum = qpNum,
      .psn = psn,
      .lid = lid,
      .gid = toGid(gid),
      .port = port,
      .mtu = mtu};
}

template <typename Field>
auto queueField(Field field) {
  return py::cpp_function(
      [field](mlx5::ExportedQueue& q) { return q.info().*field; }, NoGil());
}

void initMlx5(py::module& torch_C) {
  auto m = torch_C.def_submodule(
      "_distributed_ibverbs_mlx5", "mlx5 direct verbs bindings");

  auto pyCqInfo = py::class_<mlx5::CqInfo>(
      m,
      "CqInfo",
      R"(Host ring addresses and geometry of an exported mlx5 completion queue.)");
  auto pyExportedQueue = py::class_<
      mlx5::ExportedQueue,
      IntrusivePtrNoGilDestructor<mlx5::ExportedQueue>>(
      m,
      "ExportedQueue",
      R"(Handle to an exported mlx5 queue pair's host rings, doorbell records, and UAR doorbell.

Returned by :func:`export_queue`. Supports the context-manager protocol.
Destroying or garbage-collecting this object automatically calls :meth:`close`
and releases the hold on the underlying :class:`~torch.distributed._ibverbs.QueuePair`,
so callers must keep the :class:`ExportedQueue` alive until all external users
(e.g. GPU kernels) have finished referencing its exported addresses, and close
it before closing the queue pair.)");
  m.def(
       "is_available",
       &mlx5::isAvailable,
       R"(Return ``True`` if ``libibverbs`` and ``libmlx5.so.1`` loaded with required symbols.)")
      .def(
          "unavailable_reason",
          &mlx5::unavailableReason,
          R"(Return the reason mlx5 direct verbs is unavailable, or ``""`` when available.)")
      .def(
          "is_supported",
          &mlx5::isSupported,
          py::arg("ctx"),
          NoGil(),
          R"(
Return ``True`` if ``ctx`` is backed by the ``mlx5`` provider (``mlx5dv_is_supported``).

Args:
    ctx (Context): Open ibverbs device context.
)")
      .def(
          "export_queue",
          [](const IntrusivePtrNoGilDestructor<QueuePair>& qp) {
            return IntrusivePtrNoGilDestructor<mlx5::ExportedQueue>(
                mlx5::exportQueue(toIntrusive(qp)));
          },
          py::arg("qp"),
          NoGil(),
          R"(
Hand off the send/receive queues and CQs of ``qp`` for external (e.g. GPU) access.

Calls ``mlx5dv_init_obj`` to query the raw host ring, doorbell record, and
UAR/BlueFlame doorbell register addresses. Exporting permanently takes the host
data path: host ``post_*`` and ``poll`` calls on ``qp`` and its CQs raise
``RuntimeError`` and no other QP may use those CQs (even after the export closes).
``qp.close()`` fails until the returned :class:`ExportedQueue` is closed or
garbage-collected; keep the returned handle alive until every external user
(e.g. GPU kernel) has finished referencing its exported addresses.

Args:
    qp (QueuePair): Unused mlx5 RC queue pair with exclusive CQs.

Returns:
    ExportedQueue: Handle owning the exported data path and host queue addresses.
)");

  pyCqInfo
      .def_readonly(
          "buf",
          &mlx5::CqInfo::buf,
          R"(Host virtual address of the CQE ring buffer.)")
      .def_readonly(
          "dbrec",
          &mlx5::CqInfo::dbrec,
          R"(Host virtual address of the 32-bit big-endian CQ doorbell record.)")
      .def_readonly(
          "cqe_cnt",
          &mlx5::CqInfo::cqeCnt,
          R"(Number of CQE slots in the ring.)")
      .def_readonly(
          "cqe_size",
          &mlx5::CqInfo::cqeSize,
          R"(Size of each CQE slot in bytes (typically 64).)")
      .def_readonly(
          "cqn", &mlx5::CqInfo::cqn, R"(Hardware completion queue number.)")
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
  pyExportedQueue
      .def_property_readonly(
          "closed",
          py::cpp_function(&mlx5::ExportedQueue::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &mlx5::ExportedQueue::close,
          NoGil(),
          R"(Release the external hold on the queue pair so ``qp.close()`` may proceed. Idempotent.)")
      .def(
          "init_rings",
          &mlx5::ExportedQueue::initRings,
          py::kw_only(),
          py::arg("post_empty_receives") = true,
          NoGil(),
          R"(
Initialize exported CQ and RQ rings in host memory for GPU-driven use.

Call once before posting any work requests or consuming completions. Sets every
CQE opcode/owner byte in ``send_cq`` (and ``recv_cq`` if distinct) to invalid
with owner bit ``1`` and release-stores ``0`` to each CQ doorbell record. When
``post_empty_receives`` is ``True`` and ``rq_wqe_cnt > 0``, fills all receive
WQE slots with ``MLX5_INVALID_LKEY`` (zero-length scatter list) and
release-stores ``rq_wqe_cnt`` to ``rq_dbrec``.

Args:
    post_empty_receives (bool): Whether to pre-post empty receive WQEs when
        ``rq_wqe_cnt > 0`` (default: ``True``).
)")
      .def("__enter__", [](py::object self) { return self; })
      .def(
          "__exit__",
          [](mlx5::ExportedQueue& q, const py::args&) {
            py::gil_scoped_release release;
            q.close();
          })
      .def_property_readonly(
          "qpn",
          queueField(&QueueInfo::qpn),
          R"(24-bit hardware queue pair number.)")
      .def_property_readonly(
          "sq_buf",
          queueField(&QueueInfo::sqBuf),
          R"(Host virtual address of the send queue WQE ring.)")
      .def_property_readonly(
          "sq_wqe_cnt",
          queueField(&QueueInfo::sqWqeCnt),
          R"(Number of WQEBB slots in the send queue ring.)")
      .def_property_readonly(
          "sq_stride",
          queueField(&QueueInfo::sqStride),
          R"(Send queue WQEBB stride in bytes (typically 64).)")
      .def_property_readonly(
          "rq_buf",
          queueField(&QueueInfo::rqBuf),
          R"(Host virtual address of the receive queue WQE ring.)")
      .def_property_readonly(
          "rq_wqe_cnt",
          queueField(&QueueInfo::rqWqeCnt),
          R"(Number of WQE slots in the receive queue ring.)")
      .def_property_readonly(
          "rq_stride",
          queueField(&QueueInfo::rqStride),
          R"(Receive queue WQE stride in bytes.)")
      .def_property_readonly(
          "sq_dbrec",
          queueField(&QueueInfo::sqDbrec),
          R"(Host virtual address of the 32-bit big-endian send doorbell record.)")
      .def_property_readonly(
          "rq_dbrec",
          queueField(&QueueInfo::rqDbrec),
          R"(Host virtual address of the 32-bit big-endian receive doorbell record.)")
      .def_property_readonly(
          "bf_reg",
          queueField(&QueueInfo::bfReg),
          R"(Host virtual address of the UAR doorbell / BlueFlame register.)")
      .def_property_readonly(
          "bf_size",
          queueField(&QueueInfo::bfSize),
          R"(BlueFlame buffer size in bytes, or ``0`` for a plain doorbell register.)")
      .def_property_readonly(
          "send_cq",
          queueField(&QueueInfo::sendCq),
          R"(:class:`CqInfo` for the send completion queue.)")
      .def_property_readonly(
          "recv_cq",
          queueField(&QueueInfo::recvCq),
          R"(:class:`CqInfo` for the receive completion queue.)")
      .def(
          "__repr__",
          [](mlx5::ExportedQueue& q) {
            auto info = q.tryInfo();
            if (!info) {
              return std::string("ExportedQueue(closed)");
            }
            return "ExportedQueue(qpn=" + std::to_string(info->qpn) +
                ", sq_wqe_cnt=" + std::to_string(info->sqWqeCnt) +
                ", rq_wqe_cnt=" + std::to_string(info->rqWqeCnt) +
                ", bf_size=" + std::to_string(info->bfSize) + ")";
          },
          NoGil());
}

PyObject* ibverbs_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
#ifdef Py_GIL_DISABLED
  static PyMutex initMutex = {0};
  struct InitLock {
    InitLock() {
      PyMutex_Lock(&initMutex);
    }
    ~InitLock() {
      PyMutex_Unlock(&initMutex);
    }
  } lock;
#endif
  static bool initialized = false;
  if (initialized) {
    Py_RETURN_TRUE;
  }
  auto torch_C = py::module::import("torch._C");
  auto m = torch_C.def_submodule("_distributed_ibverbs", "ibverbs bindings");

  // OSError comes first, so that its constructor sets errno.
  py::tuple bases = py::make_tuple(
      py::handle(PyExc_OSError), py::handle(THPException_DistNetworkError));
  PyObject* exc = PyErr_NewExceptionWithDoc(
      "torch.distributed._ibverbs.IbVerbsError",
      "Raised when an ibverbs call fails; inherits OSError and carries errno.",
      bases.ptr(),
      nullptr);
  TORCH_CHECK_PYTHON(exc);
  ibverbsErrorType = exc;
  m.attr("IbVerbsError") = ibverbsErrorType;
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) {
        std::rethrow_exception(p);
      }
    } catch (const IbVerbsError& e) {
      py::object args = py::make_tuple(e.errnum(), e.what_without_backtrace());
      PyErr_SetObject(ibverbsErrorType.ptr(), args.ptr());
    }
  });

  auto pyAccessFlags = bindEnum<abi::ibv_access_flags>(
      m,
      "IntFlag",
      "AccessFlags",
      R"(Memory region and queue pair access flags (``ibv_access_flags``).)",
      {{"LOCAL_WRITE", abi::IBV_ACCESS_LOCAL_WRITE},
       {"REMOTE_WRITE", abi::IBV_ACCESS_REMOTE_WRITE},
       {"REMOTE_READ", abi::IBV_ACCESS_REMOTE_READ},
       {"REMOTE_ATOMIC", abi::IBV_ACCESS_REMOTE_ATOMIC},
       {"RELAXED_ORDERING", abi::IBV_ACCESS_RELAXED_ORDERING}});
  m.attr("DEFAULT_QP_ACCESS") = pyAccessFlags(kQpAccess);
  m.attr("DEFAULT_MR_ACCESS") = pyAccessFlags(kMrAccess);

  bindEnum<abi::ibv_qp_state>(
      m,
      "IntEnum",
      "QPState",
      R"(Queue pair state machine values (``ibv_qp_state``).)",
      {{"RESET", abi::IBV_QPS_RESET},
       {"INIT", abi::IBV_QPS_INIT},
       {"RTR", abi::IBV_QPS_RTR},
       {"RTS", abi::IBV_QPS_RTS},
       {"SQD", abi::IBV_QPS_SQD},
       {"SQE", abi::IBV_QPS_SQE},
       {"ERR", abi::IBV_QPS_ERR}});
  bindEnum<abi::ibv_mtu>(
      m,
      "IntEnum",
      "MTU",
      R"(InfiniBand / RoCE path MTU encoding (``ibv_mtu``).)",
      {{"MTU_256", abi::IBV_MTU_256},
       {"MTU_512", abi::IBV_MTU_512},
       {"MTU_1024", abi::IBV_MTU_1024},
       {"MTU_2048", abi::IBV_MTU_2048},
       {"MTU_4096", abi::IBV_MTU_4096}});
  bindEnum<abi::ibv_port_state>(
      m,
      "IntEnum",
      "PortState",
      R"(Logical port state (``ibv_port_state``).)",
      {{"NOP", abi::IBV_PORT_NOP},
       {"DOWN", abi::IBV_PORT_DOWN},
       {"INIT", abi::IBV_PORT_INIT},
       {"ARMED", abi::IBV_PORT_ARMED},
       {"ACTIVE", abi::IBV_PORT_ACTIVE},
       {"ACTIVE_DEFER", abi::IBV_PORT_ACTIVE_DEFER}});
  bindEnum<abi::ibv_link_layer>(
      m,
      "IntEnum",
      "LinkLayer",
      R"(Port link layer protocol (``IBV_LINK_LAYER_*``).)",
      {{"UNSPECIFIED", abi::IBV_LINK_LAYER_UNSPECIFIED},
       {"INFINIBAND", abi::IBV_LINK_LAYER_INFINIBAND},
       {"ETHERNET", abi::IBV_LINK_LAYER_ETHERNET}});
  bindEnum<abi::ibv_wc_status>(
      m,
      "IntEnum",
      "WCStatus",
      R"(Work completion status codes (``ibv_wc_status``).)",
      {{"SUCCESS", abi::IBV_WC_SUCCESS},
       {"LOC_LEN_ERR", abi::IBV_WC_LOC_LEN_ERR},
       {"LOC_QP_OP_ERR", abi::IBV_WC_LOC_QP_OP_ERR},
       {"LOC_EEC_OP_ERR", abi::IBV_WC_LOC_EEC_OP_ERR},
       {"LOC_PROT_ERR", abi::IBV_WC_LOC_PROT_ERR},
       {"WR_FLUSH_ERR", abi::IBV_WC_WR_FLUSH_ERR},
       {"MW_BIND_ERR", abi::IBV_WC_MW_BIND_ERR},
       {"BAD_RESP_ERR", abi::IBV_WC_BAD_RESP_ERR},
       {"LOC_ACCESS_ERR", abi::IBV_WC_LOC_ACCESS_ERR},
       {"REM_INV_REQ_ERR", abi::IBV_WC_REM_INV_REQ_ERR},
       {"REM_ACCESS_ERR", abi::IBV_WC_REM_ACCESS_ERR},
       {"REM_OP_ERR", abi::IBV_WC_REM_OP_ERR},
       {"RETRY_EXC_ERR", abi::IBV_WC_RETRY_EXC_ERR},
       {"RNR_RETRY_EXC_ERR", abi::IBV_WC_RNR_RETRY_EXC_ERR},
       {"LOC_RDD_VIOL_ERR", abi::IBV_WC_LOC_RDD_VIOL_ERR},
       {"REM_INV_RD_REQ_ERR", abi::IBV_WC_REM_INV_RD_REQ_ERR},
       {"REM_ABORT_ERR", abi::IBV_WC_REM_ABORT_ERR},
       {"INV_EECN_ERR", abi::IBV_WC_INV_EECN_ERR},
       {"INV_EEC_STATE_ERR", abi::IBV_WC_INV_EEC_STATE_ERR},
       {"FATAL_ERR", abi::IBV_WC_FATAL_ERR},
       {"RESP_TIMEOUT_ERR", abi::IBV_WC_RESP_TIMEOUT_ERR},
       {"GENERAL_ERR", abi::IBV_WC_GENERAL_ERR},
       {"TM_ERR", abi::IBV_WC_TM_ERR},
       {"TM_RNDV_INCOMPLETE", abi::IBV_WC_TM_RNDV_INCOMPLETE}});
  bindEnum<abi::ibv_wc_opcode>(
      m,
      "IntEnum",
      "WCOpcode",
      R"(Work completion operation codes (``ibv_wc_opcode``).)",
      {{"SEND", abi::IBV_WC_SEND},
       {"RDMA_WRITE", abi::IBV_WC_RDMA_WRITE},
       {"RDMA_READ", abi::IBV_WC_RDMA_READ},
       {"COMP_SWAP", abi::IBV_WC_COMP_SWAP},
       {"FETCH_ADD", abi::IBV_WC_FETCH_ADD},
       {"RECV", abi::IBV_WC_RECV},
       {"RECV_RDMA_WITH_IMM", abi::IBV_WC_RECV_RDMA_WITH_IMM}});

  auto pyDevice = py::class_<DeviceInfo>(
      m,
      "Device",
      R"(Descriptor for an RDMA device returned by :func:`get_device_list`.)");
  auto pyPortAttr = py::class_<PortAttr>(
      m,
      "PortAttr",
      R"(Port attributes returned by :meth:`Context.query_port` (``ibv_port_attr``).)");
  auto pyDeviceAttr = py::class_<DeviceAttr>(
      m,
      "DeviceAttr",
      R"(Device capabilities returned by :meth:`Context.query_device` (``ibv_device_attr``).)");
  auto pyContext = py::class_<Context, IntrusivePtrNoGilDestructor<Context>>(
      m,
      "Context",
      R"(Open ``ibv_context`` for an RDMA device.

Supports the context-manager protocol (``with open_device(...) as ctx:``).
Child resources hold a reference to their parent context; :meth:`close` raises
``RuntimeError`` while any child resource remains open.)");
  auto pyPd = py::class_<
      ProtectionDomain,
      IntrusivePtrNoGilDestructor<ProtectionDomain>>(
      m,
      "ProtectionDomain",
      R"(RDMA protection domain (``ibv_pd``) scoping memory regions and queue pairs.

Supports the context-manager protocol. :meth:`close` raises ``RuntimeError``
while any child memory region or queue pair remains open.)");
  auto pyMr =
      py::class_<MemoryRegion, IntrusivePtrNoGilDestructor<MemoryRegion>>(
          m,
          "MemoryRegion",
          R"(Registered RDMA memory region (``ibv_mr``).

Supports the context-manager protocol. Keep the underlying buffer alive
until :meth:`close` completes and peers have stopped accessing it.)");
  auto pyWc = py::class_<WorkCompletion>(
      m,
      "WorkCompletion",
      R"(Completion entry returned by :meth:`CompletionQueue.poll` (``ibv_wc``).

When ``status != WCStatus.SUCCESS``, only ``wr_id``, ``status``,
``vendor_err``, and ``qp_num`` are guaranteed valid by ``ibv_poll_cq``;
``opcode``, ``byte_len``, ``imm_data``, and ``wc_flags`` are only valid on
a successful completion.)");
  auto pyCq =
      py::class_<CompletionQueue, IntrusivePtrNoGilDestructor<CompletionQueue>>(
          m,
          "CompletionQueue",
          R"(RDMA completion queue (``ibv_cq``).

Supports the context-manager protocol. :meth:`close` raises ``RuntimeError``
while any queue pair referencing this CQ remains open.)");
  auto pyQpInfo = py::class_<QPInfo>(
      m,
      "QPInfo",
      R"(Serializable endpoint descriptor exchanged between peers to connect RC queue pairs.

Constructed via :meth:`QueuePair.local_info`, :meth:`from_bytes`, or directly.
Supports value equality, hashing, and a fixed 28-byte big-endian wire format
(``!IIH16sBB``: ``qp_num``, ``psn``, ``lid``, ``gid``, ``port``, ``mtu``).)");
  auto pyQp = py::class_<QueuePair, IntrusivePtrNoGilDestructor<QueuePair>>(
      m,
      "QueuePair",
      R"(Reliable Connected (RC) RDMA queue pair (``ibv_qp``).

Supports the context-manager protocol. Keeps its protection domain and
completion queues alive until closed.)");

  m.def(
       "is_available",
       &isAvailable,
       R"(Return ``True`` if ``libibverbs.so.1`` and its required symbols loaded.

Checks library loading only, not whether any RDMA device is present.)")
      .def(
          "unavailable_reason",
          &unavailableReason,
          R"(Return the reason ibverbs is unavailable, or ``""`` when available.)")
      .def(
          "has_dmabuf",
          &hasDmabuf,
          R"(Return ``True`` if ``ibv_reg_dmabuf_mr@IBVERBS_1.12`` resolved.

Checks symbol availability only; kernel and provider support are verified when
registering a DMA-BUF memory region.)")
      .def(
          "get_device_list",
          &getDeviceList,
          NoGil(),
          R"(Return a list of :class:`Device` objects for RDMA devices visible to ``libibverbs``.)")
      .def(
          "open_device",
          [](const std::string& name) {
            return IntrusivePtrNoGilDestructor<Context>(Context::open(name));
          },
          py::arg("name"),
          NoGil(),
          R"(
Open an RDMA device by name and return its :class:`Context`.

Args:
    name (str): Device name as reported by :func:`get_device_list` (e.g. ``"mlx5_0"``).

Returns:
    Context: Open device context.

Raises:
    ValueError: If no ibverbs device matches ``name``.
    IbVerbsError: If ``ibv_open_device`` fails.
)");

  pyDevice
      .def_readonly(
          "name",
          &DeviceInfo::name,
          R"(Kernel ibverbs device name (e.g. ``"mlx5_0"``).)")
      .def_readonly(
          "guid",
          &DeviceInfo::guid,
          R"(64-bit device node GUID in host byte order.)")
      .def(
          "open",
          [](const DeviceInfo& d) {
            return IntrusivePtrNoGilDestructor<Context>(Context::open(d.name));
          },
          NoGil(),
          R"(Open this device and return a :class:`Context`.)")
      .def("__repr__", [](const DeviceInfo& d) {
        return "Device(name='" + d.name + "')";
      });

  pyPortAttr
      .def_readonly(
          "state",
          &PortAttr::state,
          R"(Logical port state as a :class:`PortState` integer value.)")
      .def_readonly(
          "max_mtu",
          &PortAttr::maxMtu,
          R"(Maximum supported MTU as an :class:`MTU` integer value.)")
      .def_readonly(
          "active_mtu",
          &PortAttr::activeMtu,
          R"(Active link MTU as an :class:`MTU` integer value.)")
      .def_readonly(
          "gid_tbl_len",
          &PortAttr::gidTblLen,
          R"(Number of entries in the port GID table.)")
      .def_readonly(
          "port_cap_flags",
          &PortAttr::portCapFlags,
          R"(Bitmask of ``ibv_port_cap_flags`` supported by the port.)")
      .def_readonly(
          "max_msg_sz",
          &PortAttr::maxMsgSz,
          R"(Maximum message size in bytes.)")
      .def_readonly(
          "lid",
          &PortAttr::lid,
          R"(16-bit InfiniBand Local Identifier (``0`` on RoCE/Ethernet).)")
      .def_readonly(
          "active_width",
          &PortAttr::activeWidth,
          R"(Active link width encoding from ``ibv_port_attr.active_width``.)")
      .def_readonly(
          "active_speed",
          &PortAttr::activeSpeed,
          R"(Active link speed encoding from ``ibv_port_attr.active_speed``.)")
      .def_readonly(
          "phys_state",
          &PortAttr::physState,
          R"(Physical port state code from ``ibv_port_attr.phys_state``.)")
      .def_readonly(
          "link_layer",
          &PortAttr::linkLayer,
          R"(Link layer type as a :class:`LinkLayer` integer value.)");

  pyDeviceAttr
      .def_readonly(
          "fw_ver", &DeviceAttr::fwVer, R"(Device firmware version string.)")
      .def_readonly(
          "node_guid",
          &DeviceAttr::nodeGuid,
          R"(64-bit node GUID from ``ibv_device_attr.node_guid``.)")
      .def_readonly(
          "vendor_id", &DeviceAttr::vendorId, R"(IEEE OUI vendor identifier.)")
      .def_readonly(
          "vendor_part_id",
          &DeviceAttr::vendorPartId,
          R"(Vendor-assigned PCI device/part ID.)")
      .def_readonly(
          "hw_ver", &DeviceAttr::hwVer, R"(Hardware revision number.)")
      .def_readonly(
          "max_qp",
          &DeviceAttr::maxQp,
          R"(Maximum number of supported queue pairs.)")
      .def_readonly(
          "max_qp_wr",
          &DeviceAttr::maxQpWr,
          R"(Maximum outstanding work requests per queue.)")
      .def_readonly(
          "max_sge",
          &DeviceAttr::maxSge,
          R"(Maximum scatter/gather entries per work request.)")
      .def_readonly(
          "max_cq",
          &DeviceAttr::maxCq,
          R"(Maximum number of supported completion queues.)")
      .def_readonly(
          "max_cqe",
          &DeviceAttr::maxCqe,
          R"(Maximum number of entries per completion queue.)")
      .def_readonly(
          "max_mr",
          &DeviceAttr::maxMr,
          R"(Maximum number of supported memory regions.)")
      .def_readonly(
          "max_mr_size",
          &DeviceAttr::maxMrSize,
          R"(Maximum contiguous memory region size in bytes.)")
      .def_readonly(
          "max_pd",
          &DeviceAttr::maxPd,
          R"(Maximum number of supported protection domains.)")
      .def_readonly(
          "max_qp_rd_atom",
          &DeviceAttr::maxQpRdAtom,
          R"(Maximum incoming RDMA reads/atomics a QP can serve as responder.)")
      .def_readonly(
          "max_qp_init_rd_atom",
          &DeviceAttr::maxQpInitRdAtom,
          R"(Maximum outgoing RDMA reads/atomics a QP can initiate.)")
      .def_readonly(
          "atomic_cap",
          &DeviceAttr::atomicCap,
          R"(Atomic operation support level (``ibv_atomic_cap``: 0=none, 1=HCA, 2=global).)")
      .def_readonly(
          "phys_port_cnt",
          &DeviceAttr::physPortCnt,
          R"(Number of physical ports on the device (ports are numbered starting at 1).)");

  pyQpInfo
      .def(
          py::init(&makeQpInfo),
          py::arg("qp_num"),
          py::arg("psn"),
          py::arg("lid"),
          py::arg("gid"),
          py::arg("port"),
          py::arg("mtu"),
          R"(
Create a validated :class:`QPInfo`.

Args:
    qp_num (int): 24-bit queue pair number (``0`` to ``0xFFFFFF``).
    psn (int): 24-bit initial packet sequence number (``0`` to ``0xFFFFFF``).
    lid (int): 16-bit InfiniBand Local Identifier (``0`` on RoCE).
    gid (bytes): 16-byte Global Identifier.
    port (int): 1-based physical port number.
    mtu (int): Active port :class:`MTU` value (``1`` to ``5``).
)")
      .def_readonly("qp_num", &QPInfo::qpNum, R"(24-bit queue pair number.)")
      .def_readonly(
          "psn", &QPInfo::psn, R"(24-bit initial packet sequence number.)")
      .def_readonly(
          "lid", &QPInfo::lid, R"(16-bit InfiniBand LID (``0`` on RoCE).)")
      .def_property_readonly(
          "gid",
          [](const QPInfo& i) { return gidBytes(i.gid); },
          R"(16-byte Global Identifier (``bytes``).)")
      .def_readonly("port", &QPInfo::port, R"(1-based physical port number.)")
      .def_readonly(
          "mtu",
          &QPInfo::mtu,
          R"(Port MTU as an :class:`MTU` integer value (``1`` to ``5``).)")
      .def(
          "to_bytes",
          [](const QPInfo& i) { return py::bytes(i.toBytes()); },
          R"(Serialize to a 28-byte big-endian wire representation (``!IIH16sBB``).)")
      .def_static(
          "from_bytes",
          [](const py::bytes& data) { return QPInfo::fromBytes(data); },
          py::arg("data"),
          R"(
Deserialize and validate a :class:`QPInfo` from 28 wire bytes produced by :meth:`to_bytes`.

Args:
    data (bytes): 28-byte big-endian payload.

Returns:
    QPInfo: Decoded endpoint descriptor.

Raises:
    ValueError: If length is not 28 or any field is out of range.
)")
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

  pyWc.def_readonly(
          "wr_id",
          &WorkCompletion::wrId,
          R"(64-bit caller-assigned work request identifier.)")
      .def_readonly(
          "status",
          &WorkCompletion::status,
          R"(Completion status as a :class:`WCStatus` integer value (``0`` = success).)")
      .def_readonly(
          "opcode",
          &WorkCompletion::opcode,
          R"(Operation type as a :class:`WCOpcode` integer value (valid when ``status == WCStatus.SUCCESS``).)")
      .def_readonly(
          "vendor_err",
          &WorkCompletion::vendorErr,
          R"(Provider-specific error syndrome when ``status != WCStatus.SUCCESS``.)")
      .def_readonly(
          "byte_len",
          &WorkCompletion::byteLen,
          R"(Number of bytes transferred (valid for successful receives and RDMA reads).)")
      .def_readonly(
          "imm_data",
          &WorkCompletion::immData,
          R"(32-bit immediate value in host byte order when ``status == WCStatus.SUCCESS`` and ``wc_flags & (1 << 1)`` (``IBV_WC_WITH_IMM``) is set, else ``0``.)")
      .def_readonly(
          "qp_num",
          &WorkCompletion::qpNum,
          R"(Local queue pair number that produced this completion.)")
      .def_readonly(
          "wc_flags",
          &WorkCompletion::wcFlags,
          R"(Bitmask of ``ibv_wc_flags`` (bit 1 = ``IBV_WC_WITH_IMM``; valid when ``status == WCStatus.SUCCESS``).)")
      .def_property_readonly(
          "status_str",
          &WorkCompletion::statusStr,
          R"(Human-readable status string from ``ibv_wc_status_str``.)")
      .def("__repr__", [](const WorkCompletion& w) {
        return "WorkCompletion(wr_id=" + std::to_string(w.wrId) +
            ", status=" + std::to_string(w.status) +
            ", opcode=" + std::to_string(w.opcode) +
            ", byte_len=" + std::to_string(w.byteLen) + ")";
      });

  pyContext
      .def_property_readonly(
          "name",
          &Context::name,
          R"(Device name of this context (e.g. ``"mlx5_0"``).)")
      .def_property_readonly(
          "closed",
          py::cpp_function(&Context::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &Context::close,
          NoGil(),
          R"(Close the underlying ``ibv_context``. Idempotent.

Raises:
    RuntimeError: If any child resource belonging to this context is still open.
    IbVerbsError: If ``ibv_close_device`` fails.)")
      .def(
          "query_port",
          &Context::queryPort,
          py::arg("port"),
          NoGil(),
          R"(
Query attributes of a physical port (``ibv_query_port``).

Args:
    port (int): 1-based physical port number.

Returns:
    PortAttr: Port state, MTU, GID table length, LID, and link attributes.
)")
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
          py::arg("index"),
          R"(
Query a 16-byte Global Identifier (GID) table entry (``ibv_query_gid``).

Args:
    port (int): 1-based physical port number.
    index (int): Non-negative GID table index.

Returns:
    bytes: 16-byte GID.
)")
      .def(
          "query_device",
          &Context::queryDevice,
          NoGil(),
          R"(Query device capabilities (``ibv_query_device``) and return a :class:`DeviceAttr`.)")
      .def(
          "alloc_pd",
          [](Context& c) {
            return IntrusivePtrNoGilDestructor<ProtectionDomain>(c.allocPd());
          },
          NoGil(),
          R"(Allocate a :class:`ProtectionDomain` (``ibv_alloc_pd``) on this context.)")
      .def(
          "create_cq",
          [](Context& c, int cqe) {
            return IntrusivePtrNoGilDestructor<CompletionQueue>(
                c.createCq(cqe));
          },
          py::arg("cqe"),
          NoGil(),
          R"(
Create a :class:`CompletionQueue` (``ibv_create_cq``).

Args:
    cqe (int): Minimum number of completion queue entries (must be positive).
        The provider may allocate more; check :attr:`CompletionQueue.cqe`.

Returns:
    CompletionQueue: New completion queue.
)")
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

  pyPd.def_property_readonly(
          "context",
          [](const ProtectionDomain& pd) {
            return IntrusivePtrNoGilDestructor<Context>(pd.context());
          },
          R"(Parent :class:`Context` of this protection domain.)")
      .def_property_readonly(
          "closed",
          py::cpp_function(&ProtectionDomain::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &ProtectionDomain::close,
          NoGil(),
          R"(Deallocate the ``ibv_pd``. Idempotent.

Raises:
    RuntimeError: If any child memory region or queue pair is still open.
    IbVerbsError: If ``ibv_dealloc_pd`` fails.)")
      .def(
          "reg_mr",
          [](ProtectionDomain& pd,
             uint64_t addr,
             size_t length,
             unsigned int access) {
            return IntrusivePtrNoGilDestructor<MemoryRegion>(
                pd.regMr(addr, length, access));
          },
          py::arg("addr"),
          py::arg("length"),
          py::arg("access") = kMrAccess,
          NoGil(),
          R"(
Register a host virtual address range with the NIC (``ibv_reg_mr``).

The caller must keep the backing memory alive until the returned
:class:`MemoryRegion` is closed.

Args:
    addr (int): Start host virtual address (e.g. ``tensor.data_ptr()``).
    length (int): Positive length in bytes.
    access (int): Bitmask of :class:`AccessFlags` (default: ``DEFAULT_MR_ACCESS``).

Returns:
    MemoryRegion: Registered memory region.
)")
      .def(
          "reg_dmabuf_mr",
          [](ProtectionDomain& pd,
             uint64_t offset,
             size_t length,
             uint64_t iova,
             int fd,
             unsigned int access) {
            return IntrusivePtrNoGilDestructor<MemoryRegion>(
                pd.regDmabufMr(offset, length, iova, fd, access));
          },
          py::arg("offset"),
          py::arg("length"),
          py::arg("iova"),
          py::arg("fd"),
          py::kw_only(),
          py::arg("access") = kMrAccess,
          NoGil(),
          R"(
Register a DMA-BUF file descriptor range (``ibv_reg_dmabuf_mr``).

Requires ``libibverbs`` with ``ibv_reg_dmabuf_mr@IBVERBS_1.12`` (check symbol
availability with :func:`has_dmabuf`) as well as kernel and provider DMA-BUF
support. Does not take ownership of ``fd``; close ``fd`` after registration
returns. Pass ``mr.iova`` (not ``mr.addr``) in work requests.

Args:
    offset (int): Byte offset within the DMA-BUF.
    length (int): Positive length in bytes.
    iova (int): I/O virtual address used by the NIC in work requests.
    fd (int): Non-negative DMA-BUF file descriptor.
    access (int): Bitmask of :class:`AccessFlags` (default: ``DEFAULT_MR_ACCESS``).

Returns:
    MemoryRegion: Registered DMA-BUF memory region.
)")
      .def(
          "create_qp",
          [](ProtectionDomain& pd,
             const IntrusivePtrNoGilDestructor<CompletionQueue>& sendCq,
             const IntrusivePtrNoGilDestructor<CompletionQueue>& recvCq,
             uint32_t maxSendWr,
             uint32_t maxRecvWr,
             uint32_t maxSendSge,
             uint32_t maxRecvSge,
             uint32_t maxInlineData) {
            return IntrusivePtrNoGilDestructor<QueuePair>(pd.createQp(
                toIntrusive(sendCq),
                toIntrusive(recvCq),
                maxSendWr,
                maxRecvWr,
                maxSendSge,
                maxRecvSge,
                maxInlineData));
          },
          py::arg("send_cq"),
          py::arg("recv_cq"),
          py::kw_only(),
          py::arg("max_send_wr") = 256,
          py::arg("max_recv_wr") = 256,
          py::arg("max_send_sge") = 1,
          py::arg("max_recv_sge") = 1,
          py::arg("max_inline_data") = 0,
          NoGil(),
          R"(
Create a Reliable Connected (``IBV_QPT_RC``) :class:`QueuePair` in ``QPState.RESET``.

Both completion queues must belong to this protection domain's :class:`Context`
and may be the same object.

Args:
    send_cq (CompletionQueue): Completion queue for send work requests.
    recv_cq (CompletionQueue): Completion queue for receive work requests.
    max_send_wr (int): Requested send queue capacity (default: ``256``).
    max_recv_wr (int): Requested receive queue capacity (default: ``256``).
    max_send_sge (int): Max scatter/gather entries per send WQE (default: ``1``).
    max_recv_sge (int): Max scatter/gather entries per receive WQE (default: ``1``).
    max_inline_data (int): Max inline payload bytes per send WQE (default: ``0``).

Returns:
    QueuePair: New RC queue pair.
)")
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](ProtectionDomain& pd, py::args) {
        py::gil_scoped_release release;
        pd.close();
      });

  pyMr.def_property_readonly(
          "closed",
          py::cpp_function(&MemoryRegion::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &MemoryRegion::close,
          NoGil(),
          R"(Deregister the ``ibv_mr`` (``ibv_dereg_mr``). Idempotent.)")
      .def_property_readonly(
          "iova",
          py::cpp_function(&MemoryRegion::iova, NoGil()),
          R"(I/O virtual address to pass in work requests (local and remote).

Prefer ``iova`` over ``addr``: for DMA-BUF registrations, ``libibverbs``
stores the DMA-BUF offset in ``addr`` instead of the virtual address.)")
      .def_property_readonly(
          "addr",
          py::cpp_function(&MemoryRegion::addr, NoGil()),
          R"(Raw ``ibv_mr.addr`` value (host address for ``reg_mr``, DMA-BUF offset for ``reg_dmabuf_mr``).)")
      .def_property_readonly(
          "length",
          py::cpp_function(&MemoryRegion::length, NoGil()),
          R"(Registered length in bytes.)")
      .def_property_readonly(
          "lkey",
          py::cpp_function(&MemoryRegion::lkey, NoGil()),
          R"(32-bit local memory key for local scatter/gather entries.)")
      .def_property_readonly(
          "rkey",
          py::cpp_function(&MemoryRegion::rkey, NoGil()),
          R"(32-bit remote memory key to share with peers for RDMA read/write/atomic ops.)")
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](MemoryRegion& mr, py::args) {
        py::gil_scoped_release release;
        mr.close();
      });

  pyCq.def_property_readonly(
          "closed",
          py::cpp_function(&CompletionQueue::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &CompletionQueue::close,
          NoGil(),
          R"(Destroy the ``ibv_cq`` (``ibv_destroy_cq``). Idempotent.

Raises:
    RuntimeError: If any queue pair using this CQ is still open.
    IbVerbsError: If ``ibv_destroy_cq`` fails.)")
      .def_property_readonly(
          "cqe",
          py::cpp_function(&CompletionQueue::cqe, NoGil()),
          R"(Actual completion queue capacity allocated by the provider.)")
      .def(
          "poll",
          &CompletionQueue::poll,
          py::arg("max_entries") = 16,
          NoGil(),
          R"(
Non-blocking poll for completed work requests (``ibv_poll_cq``).

Returns immediately with an empty list if no completions are ready.
``max_entries`` is capped at ``max(cq.cqe, 1)``.

Args:
    max_entries (int): Positive maximum number of entries to retrieve (default: ``16``).

Returns:
    list[WorkCompletion]: Polled completion entries (possibly empty).

Raises:
    ValueError: If ``max_entries <= 0``.
    RuntimeError: If the CQ is closed or owned externally (e.g. exported via ``mlx5``).
    IbVerbsError: If ``ibv_poll_cq`` reports a provider error.
)")
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](CompletionQueue& cq, py::args) {
        py::gil_scoped_release release;
        cq.close();
      });

  pyQp.def_property_readonly(
          "closed",
          py::cpp_function(&QueuePair::closed, NoGil()),
          R"(``True`` if :meth:`close` has been called.)")
      .def(
          "close",
          &QueuePair::close,
          NoGil(),
          R"(Destroy the ``ibv_qp`` (``ibv_destroy_qp``). Idempotent.

Raises:
    RuntimeError: If an external owner (e.g. ``mlx5.ExportedQueue``) still holds its data path.
    IbVerbsError: If ``ibv_destroy_qp`` fails.)")
      .def_property_readonly(
          "qp_num",
          py::cpp_function(&QueuePair::qpNum, NoGil()),
          R"(24-bit local queue pair number assigned by the device.)")
      .def_property_readonly(
          "state",
          py::cpp_function(&QueuePair::state, NoGil()),
          R"(Current queue pair state queried via ``ibv_query_qp``, as a :class:`QPState` integer.)")
      .def(
          "local_info",
          &QueuePair::localInfo,
          py::arg("port"),
          py::arg("gid_index"),
          py::arg("psn") = 0,
          NoGil(),
          R"(
Build a :class:`QPInfo` describing this queue pair to send to a remote peer.

Args:
    port (int): 1-based physical port number.
    gid_index (int): GID table index on ``port``.
    psn (int): 24-bit initial packet sequence number (``0`` to ``0xFFFFFF``, default: ``0``).

Returns:
    QPInfo: Local endpoint descriptor.
)")
      .def(
          "to_init",
          &QueuePair::toInit,
          py::arg("port") = 1,
          py::kw_only(),
          py::arg("access") = kQpAccess,
          py::arg("pkey_index") = 0,
          NoGil(),
          R"(
Transition the queue pair from ``RESET`` to ``INIT`` (``ibv_modify_qp``).

Args:
    port (int): 1-based physical port number (default: ``1``).
    access (int): Bitmask of :class:`AccessFlags` for permitted remote operations
        (default: ``DEFAULT_QP_ACCESS``).
    pkey_index (int): Partition key table index (default: ``0``).
)")
      .def(
          "to_rtr",
          &QueuePair::toRtr,
          py::arg("remote"),
          py::arg("sgid_index"),
          py::kw_only(),
          py::arg("mtu") = std::nullopt,
          py::arg("hop_limit") = 255,
          py::arg("traffic_class") = 0,
          py::arg("max_dest_rd_atomic") = std::nullopt,
          py::arg("min_rnr_timer") = 12,
          py::arg("sl") = 0,
          NoGil(),
          R"(
Transition the queue pair from ``INIT`` to ``RTR`` (Ready to Receive).

Args:
    remote (QPInfo): Remote peer's :class:`QPInfo`.
    sgid_index (int): Local GID table index on the bound port.
    mtu (int | None): Path :class:`MTU` value (``1`` to ``5``).
        ``None`` selects ``min(local_active_mtu, remote.mtu)``.
    hop_limit (int): GRH / IPv6 hop limit (``0`` to ``255``, default: ``255``).
    traffic_class (int): RoCE / GRH traffic class (DSCP+ECN byte, ``0`` to ``255``, default: ``0``).
    max_dest_rd_atomic (int | None): Max incoming RDMA reads/atomics handled as responder.
        ``None`` uses the local device's ``max_qp_rd_atom`` (clamped to ``255``).
    min_rnr_timer (int): 5-bit InfiniBand minimum RNR NAK timer code (``0`` to ``31``,
        ``ibv_qp_attr.min_rnr_timer``). Encodes the delay a peer waits after receiving
        an RNR NAK before retrying: ``0`` = 655.36 ms, ``1`` = 0.01 ms,
        ``12`` = 0.32 ms (default), ``31`` = 491.52 ms.
    sl (int): 4-bit InfiniBand Service Level (``0`` to ``15``, default: ``0``).
)")
      .def(
          "to_rts",
          &QueuePair::toRts,
          py::arg("psn") = 0,
          py::kw_only(),
          py::arg("timeout") = 14,
          py::arg("retry_cnt") = 7,
          py::arg("rnr_retry") = 7,
          py::arg("max_rd_atomic") = std::nullopt,
          NoGil(),
          R"(
Transition the queue pair from ``RTR`` to ``RTS`` (Ready to Send).

Args:
    psn (int): 24-bit starting send-queue PSN (``0`` to ``0xFFFFFF``, default: ``0``).
        Must match the ``psn`` advertised to the peer in :meth:`local_info`.
    timeout (int): 5-bit InfiniBand local ACK timeout exponent (``0`` to ``31``,
        ``ibv_qp_attr.timeout``). ``0`` means infinite timeout; ``1`` to ``31``
        specify ``4.096 us * 2**timeout`` (default ``14`` is ~67.1 ms; ``18`` is ~1.07 s).
    retry_cnt (int): 3-bit transport retry count (``0`` to ``7``, default: ``7``)
        on ACK timeout or sequence errors before entering error state.
    rnr_retry (int): 3-bit Receiver Not Ready (RNR) retry count (``0`` to ``7``,
        default: ``7``). ``0`` to ``6`` specify a finite count; ``7`` means infinite retries.
    max_rd_atomic (int | None): Max outstanding RDMA reads/atomics initiated by this QP.
        ``None`` uses the local device's ``max_qp_init_rd_atom`` (clamped to ``255``).
)")
      .def(
          "post_write",
          &QueuePair::postWrite,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("length"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::kw_only(),
          py::arg("imm") = std::nullopt,
          py::arg("signaled") = true,
          NoGil(),
          R"(
Post an RDMA Write (or Write with Immediate) work request (``ibv_post_send``).

Args:
    wr_id (int): 64-bit caller-chosen work request identifier.
    local_addr (int): Local IOVA within a registered :class:`MemoryRegion`.
    length (int): Transfer size in bytes (may be ``0``).
    lkey (int): Local memory region ``lkey``.
    remote_addr (int): Remote IOVA within the peer's :class:`MemoryRegion`.
    rkey (int): Remote memory region ``rkey``.
    imm (int | None): Optional 32-bit unsigned immediate value in host byte order.
        When set, posts ``IBV_WR_RDMA_WRITE_WITH_IMM`` and consumes one remote receive WQE.
    signaled (bool): If ``True`` (default), request a send CQ completion.
)")
      .def(
          "post_read",
          &QueuePair::postRead,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("length"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::kw_only(),
          py::arg("signaled") = true,
          NoGil(),
          R"(
Post an RDMA Read work request (``IBV_WR_RDMA_READ``).

Args:
    wr_id (int): 64-bit caller-chosen work request identifier.
    local_addr (int): Local destination IOVA.
    length (int): Positive transfer size in bytes.
    lkey (int): Local memory region ``lkey``.
    remote_addr (int): Remote source IOVA.
    rkey (int): Remote memory region ``rkey``.
    signaled (bool): If ``True`` (default), request a send CQ completion.
)")
      .def(
          "post_fetch_add",
          &QueuePair::postFetchAdd,
          py::arg("wr_id"),
          py::arg("local_addr"),
          py::arg("lkey"),
          py::arg("remote_addr"),
          py::arg("rkey"),
          py::arg("add"),
          py::kw_only(),
          py::arg("signaled") = true,
          NoGil(),
          R"(
Post a 64-bit atomic Fetch-and-Add work request (``IBV_WR_ATOMIC_FETCH_AND_ADD``).

Writes the previous remote 64-bit value into ``local_addr``.

Args:
    wr_id (int): 64-bit caller-chosen work request identifier.
    local_addr (int): Local 8-byte destination IOVA.
    lkey (int): Local memory region ``lkey``.
    remote_addr (int): 8-byte-aligned remote target IOVA.
    rkey (int): Remote memory region ``rkey``.
    add (int): 64-bit unsigned value to add atomically.
    signaled (bool): If ``True`` (default), request a send CQ completion.
)")
      .def(
          "post_recv",
          &QueuePair::postRecv,
          py::arg("wr_id"),
          py::arg("addr") = 0,
          py::arg("length") = 0,
          py::arg("lkey") = 0,
          NoGil(),
          R"(
Post a receive work request (``ibv_post_recv``).

Required on the responder side to consume incoming ``post_write(..., imm=...)``
operations. Pass ``length=0`` (the default) for a zero-SGE receive.

Args:
    wr_id (int): 64-bit caller-chosen work request identifier.
    addr (int): Local buffer IOVA (ignored when ``length == 0``).
    length (int): Receive buffer length in bytes (default: ``0``).
    lkey (int): Local memory region ``lkey`` (ignored when ``length == 0``).
)")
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
    {.ml_name = "_ibverbs_init",
     .ml_meth = ibverbs_init,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::ibverbs
