#include <torch/csrc/distributed/ibverbs/python_ibverbs.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/c10d/py/IntrusivePtrNoGilDestructor.hpp>
#include <torch/csrc/distributed/ibverbs/IbVerbs.h>
#include <torch/csrc/utils/pybind.h>

namespace torch::distributed::ibverbs {

namespace {

using torch::distributed::c10d::IntrusivePtrNoGilDestructor;
using NoGil = py::call_guard<py::gil_scoped_release>;

py::handle ibverbsErrorType;

py::bytes gidBytes(const Gid& gid) {
  return py::bytes(reinterpret_cast<const char*>(gid.data()), gid.size());
}

PyObject* ibverbs_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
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

  m.def("is_available", &isAvailable)
      .def("unavailable_reason", &unavailableReason)
      .def("has_dmabuf", &hasDmabuf)
      .def("get_device_list", &getDeviceList, NoGil())
      .def(
          "open_device",
          [](const std::string& name) {
            return IntrusivePtrNoGilDestructor<Context>(Context::open(name));
          },
          py::arg("name"),
          NoGil());

  py::class_<DeviceInfo>(m, "Device")
      .def_readonly("name", &DeviceInfo::name)
      .def_readonly("guid", &DeviceInfo::guid)
      .def(
          "open",
          [](const DeviceInfo& d) {
            return IntrusivePtrNoGilDestructor<Context>(Context::open(d.name));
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

  py::class_<Context, IntrusivePtrNoGilDestructor<Context>>(m, "Context")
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
