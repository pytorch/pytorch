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
