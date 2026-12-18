#include <torch/csrc/distributed/ibverbs/python_ibverbs.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/c10d/py/IntrusivePtrNoGilDestructor.hpp>
#include <torch/csrc/distributed/ibverbs/IbVerbs.h>
#include <torch/csrc/utils/pybind.h>

#include <initializer_list>
#include <type_traits>
#include <utility>

namespace torch::distributed::ibverbs {

namespace {

using torch::distributed::c10d::IntrusivePtrNoGilDestructor;
using NoGil = py::call_guard<py::gil_scoped_release>;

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

  initialized = true;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*)
PyMethodDef methods[] = {
    {"_ibverbs_init", ibverbs_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::ibverbs
