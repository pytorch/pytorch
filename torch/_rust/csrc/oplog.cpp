#include <torch/_rust/csrc/oplog.h>
#include <torch/_rust/csrc/op_hook.h>
#include <torch/_rust/csrc/tensor_ffi.h>

#include <ATen/autocast_mode.h>
#include <c10/core/AutogradState.h>
#include <c10/core/DefaultDtype.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/autograd/node.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/csrc/utils/tensor_memoryformats.h>

#include <cstring>
#include <stdexcept>
#include <typeinfo>

namespace torch::rust {

namespace {

using WeakTensor =
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;
using WeakStorage = c10::weak_intrusive_ptr<c10::StorageImpl>;
using K = c10::TypeKind;

constexpr std::uint32_t flag(LogFlag f) {
  return static_cast<std::uint32_t>(f);
}

constexpr std::uint8_t bit(LogBit b) {
  return static_cast<std::uint8_t>(b);
}

// See oplog_word in op_hook.h. The lowest bits: forward grad, inference
// mode, grad mode; six for the default dtype; seven per device type above
// (autocast on, and its dtype while it is on).
std::uint64_t word() {
  std::uint64_t w = 0;
  for (auto d : {at::kCPU, at::kCUDA, at::kXPU, at::kMPS}) {
    // The dtype of a device type whose autocast is off decides nothing.
    const bool on = at::autocast::is_autocast_enabled(d);
    const auto dtype = on ? at::autocast::get_autocast_dtype(d) : at::kFloat;
    w = (w << 1) | static_cast<std::uint64_t>(on);
    w = (w << 6) | (static_cast<std::uint64_t>(dtype) & 63);
  }
  w = (w << 6) |
      (static_cast<std::uint64_t>(c10::get_default_dtype_as_scalartype()) & 63);
  const auto& autograd = c10::AutogradState::get_tls_state();
  w = (w << 1) | static_cast<std::uint64_t>(autograd.get_grad_mode());
  w = (w << 1) | static_cast<std::uint64_t>(autograd.get_inference_mode());
  w = (w << 1) | static_cast<std::uint64_t>(autograd.get_fw_grad_mode());
  return w;
}

// Whether a tensor's sizes, device, layout and offset are fields of its
// TensorImpl: none of the kinds that answer for them in code of their own.
bool plain(const c10::TensorImpl& impl) {
  const c10::DispatchKeySet keys = impl.key_set();
  return !keys.has(c10::DispatchKey::Python) &&
      !keys.has(c10::DispatchKey::Functionalize) &&
      !keys.has(c10::DispatchKey::FuncTorchBatched) &&
      !keys.has(c10::DispatchKey::FuncTorchGradWrapper) &&
      !impl.is_nested() && !impl.has_symbolic_sizes_strides();
}

} // namespace

OpLogged::OpLogged(
    const c10::OperatorHandle& op,
    const torch::jit::Stack& stack,
    std::uint64_t serial) noexcept
    : op_(&op) {
  head_.serial = serial;
  try {
    arguments(stack);
  } catch (...) {
    head_.flags |= flag(LogFlag::Unreadable);
  }
  head_.args = static_cast<std::uint32_t>(values_.size());
}

OpLogged::~OpLogged() {
  if (!sent_) {
    head_.flags |= flag(LogFlag::Raised);
    send();
  }
}

void OpLogged::below(const c10::OperatorHandle& op) noexcept {
  head_.below++;
  try {
    // An op without a schema has no tags to read: the record says so.
    if (!op.hasSchema()) {
      head_.flags |= flag(LogFlag::Unreadable);
    }
    if (op.hasTag(at::Tag::nondeterministic_seeded)) {
      head_.flags |= flag(LogFlag::Draws);
    }
    if (op.hasTag(at::Tag::data_dependent_output)) {
      head_.flags |= flag(LogFlag::ReadsValue);
    }
    if (op.hasTag(at::Tag::dynamic_output_shape)) {
      head_.flags |= flag(LogFlag::DataSized);
    }
  } catch (...) {
    head_.flags |= flag(LogFlag::Unreadable);
  }
}

void OpLogged::returned(const torch::jit::Stack& stack) noexcept {
  try {
    results(stack);
  } catch (...) {
    head_.flags |= flag(LogFlag::Unreadable);
  }
  send();
}

void OpLogged::arguments(const torch::jit::Stack& stack) {
  head_.word = word();
  // An op the autograd engine runs on this thread is no call of the program.
  if (torch::autograd::get_current_node()) {
    head_.flags |= flag(LogFlag::Backward);
  }
  if (!op_->hasSchema()) {
    head_.flags |= flag(LogFlag::Unreadable);
    return;
  }
  const c10::FunctionSchema& schema = op_->schema();
  const auto& args = schema.arguments();
  // `writes` has a bit per argument.
  if (schema.is_vararg() || stack.size() < args.size() || args.size() > 64) {
    head_.flags |= flag(LogFlag::Unreadable);
    return;
  }
  auto first = stack.end() - static_cast<std::ptrdiff_t>(args.size());
  for (size_t i = 0; i < args.size(); i++) {
    value(first[static_cast<std::ptrdiff_t>(i)], *args[i].real_type());
    const c10::AliasInfo* alias = args[i].alias_info();
    if (alias && alias->isWrite()) {
      head_.writes |= std::uint64_t(1) << i;
    }
  }
  if (op_->hasTag(at::Tag::nondeterministic_seeded)) {
    head_.flags |= flag(LogFlag::Draws);
  }
  if (op_->hasTag(at::Tag::data_dependent_output)) {
    head_.flags |= flag(LogFlag::ReadsValue);
  }
  if (op_->hasTag(at::Tag::dynamic_output_shape)) {
    head_.flags |= flag(LogFlag::DataSized);
  }
}

void OpLogged::results(const torch::jit::Stack& stack) {
  if (head_.flags & flag(LogFlag::Unreadable)) {
    return;
  }
  const c10::FunctionSchema& schema = op_->schema();
  const auto& returns = schema.returns();
  if (schema.is_varret() || stack.size() < returns.size()) {
    head_.flags |= flag(LogFlag::Unreadable);
    return;
  }
  auto first = stack.end() - static_cast<std::ptrdiff_t>(returns.size());
  for (size_t i = 0; i < returns.size(); i++) {
    value(first[static_cast<std::ptrdiff_t>(i)], *returns[i].real_type());
  }
}

void OpLogged::text(LogValue& out, std::string_view s) {
  out.i = static_cast<std::int64_t>(text_.size());
  out.n = static_cast<std::uint32_t>(s.size());
  text_.append(s);
}

void OpLogged::value(const c10::IValue& v, const c10::Type& declared) {
  if (v.isTensor()) {
    tensor(v.toTensor());
    return;
  }
  const c10::Type* type = &declared;
  while (type->kind() == K::OptionalType) {
    type = type->containedType(0).get();
  }
  const K kind = type->kind();
  LogValue out{};
  out.kind = LogKind::Unknown;
  if (v.isNone()) {
    out.kind = LogKind::None;
  } else if (v.isInt()) {
    out.i = v.toInt();
    if (kind == K::IntType || kind == K::SymIntType || kind == K::NumberType) {
      out.kind = LogKind::Int;
    } else if (kind == K::ScalarTypeType) {
      out.kind = LogKind::Dtype;
    } else if (kind == K::LayoutType) {
      out.kind = LogKind::Layout;
    } else if (kind == K::MemoryFormatType) {
      out.kind = LogKind::MemoryFormat;
    }
  } else if (v.isDouble()) {
    out.f = v.toDouble();
    if (kind == K::FloatType || kind == K::SymFloatType ||
        kind == K::NumberType) {
      out.kind = LogKind::Double;
    }
  } else if (v.isBool()) {
    out.i = v.toBool();
    if (kind == K::BoolType || kind == K::SymBoolType ||
        kind == K::NumberType) {
      out.kind = LogKind::Bool;
    }
  } else if (v.isComplexDouble()) {
    const c10::complex<double> c = v.toComplexDouble();
    const double imag = c.imag();
    out.f = c.real();
    std::memcpy(&out.i, &imag, sizeof(imag));
    if (kind == K::ComplexType || kind == K::NumberType) {
      out.kind = LogKind::Complex;
    }
  } else if (v.isString()) {
    text(out, v.toStringRef());
    out.kind = LogKind::Str;
    values_.push_back(out);
    return;
  } else if (v.isDevice()) {
    const c10::Device device = v.toDevice();
    out.n = static_cast<std::uint32_t>(device.type());
    out.i = device.index();
    out.kind = LogKind::Device;
  } else if (v.isGenerator()) {
    // An address: the generator is the program's to keep alive.
    out.i = static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(
        v.toGenerator().unsafeGetGeneratorImpl()));
    out.kind = LogKind::Generator;
  } else if (v.isList()) {
    const auto members = v.toListRef();
    out.kind = LogKind::List;
    out.n = static_cast<std::uint32_t>(members.size());
    values_.push_back(out);
    const c10::Type& member =
        kind == K::ListType ? *type->containedType(0) : *type;
    for (const c10::IValue& m : members) {
      value(m, member);
    }
    return;
  }
  if (out.kind == LogKind::Unknown) {
    text(out, v.tagKind());
    head_.flags |= flag(LogFlag::Unknown);
  }
  values_.push_back(out);
}

void OpLogged::tensor(const at::Tensor& t) {
  LogValue out{};
  if (!t.defined()) {
    out.kind = LogKind::Undefined;
    values_.push_back(out);
    return;
  }
  c10::TensorImpl* impl = t.unsafeGetTensorImpl();
  const bool fields = plain(*impl);
  // A number the argument parser wrapped: its value, as the Python
  // dispatcher hands it on (torch/csrc/jit/python/pybind_utils.cpp).
  if (impl->is_wrapped_number() && fields && impl->dim() == 0 &&
      impl->device().is_cpu()) {
    out.n = 1;
    switch (t.scalar_type()) {
      case at::kDouble:
        out.kind = LogKind::Double;
        out.f = *t.const_data_ptr<double>();
        break;
      case at::kLong:
        out.kind = LogKind::Int;
        out.i = *t.const_data_ptr<std::int64_t>();
        break;
      case at::kBool:
        out.kind = LogKind::Bool;
        out.i = *t.const_data_ptr<bool>();
        break;
      case at::kComplexDouble: {
        const c10::complex<double> c = *t.const_data_ptr<c10::complex<double>>();
        const double imag = c.imag();
        out.kind = LogKind::Complex;
        out.f = c.real();
        std::memcpy(&out.i, &imag, sizeof(imag));
        break;
      }
      default:
        out.kind = LogKind::Tensor;
        break;
    }
    if (out.kind != LogKind::Tensor) {
      values_.push_back(out);
      return;
    }
  }
  LogTensor rec{};
  rec.weak = reinterpret_cast<std::uintptr_t>(
      WeakTensor(t.getIntrusivePtr()).release());
  const c10::Storage& storage = impl->unsafe_storage();
  if (storage.unsafeGetStorageImpl() != nullptr) {
    rec.storage = reinterpret_cast<std::uintptr_t>(
        storage.getWeakStorageImpl().release());
  }
  // In the record from here: what throws below leaves the counts to send().
  tensors_.push_back(rec);
  LogTensor& kept = tensors_.back();
  kept.dtype = static_cast<std::int8_t>(t.scalar_type());
  kept.layout = -1;
  kept.device_type = -1;
  kept.device_index = -1;
  kept.at = static_cast<std::uint32_t>(sizes_.size());
  if (fields) {
    const c10::Device device = impl->device();
    kept.device_type = static_cast<std::int8_t>(device.type());
    kept.device_index = static_cast<std::int8_t>(device.index());
    kept.layout = static_cast<std::int8_t>(impl->layout());
    kept.offset = impl->storage_offset();
    const c10::IntArrayRef sizes = impl->sizes();
    kept.dims = static_cast<std::uint32_t>(sizes.size());
    sizes_.append(sizes.begin(), sizes.end());
    // A sparse tensor has no strides, and asking for them raises.
    if (kept.layout == static_cast<std::int8_t>(c10::Layout::Strided)) {
      const c10::IntArrayRef strides = impl->strides();
      sizes_.append(strides.begin(), strides.end());
      kept.bits |= bit(LogBit::Strides);
    }
  } else {
    kept.bits |= bit(LogBit::NoFields);
  }
  const c10::VariableVersion& counter = impl->version_counter();
  kept.version =
      counter.enabled() ? static_cast<std::int64_t>(counter.current_version()) : -1;
  if (impl->requires_grad()) {
    kept.bits |= bit(LogBit::RequiresGrad);
  }
  // The field, not Tensor::grad_fn(): that one makes a view's node anew.
  const torch::autograd::AutogradMeta* meta =
      torch::autograd::impl::get_autograd_meta(t);
  if (meta && meta->grad_fn_) {
    kept.bits |= bit(LogBit::GradFn);
    // A node of a torch.autograd.Function: by the name in its vtable (the
    // class is not exported).
    const torch::autograd::Node& node = *meta->grad_fn_;
    if (std::strstr(typeid(node).name(), "PyNode") != nullptr) {
      kept.bits |= bit(LogBit::PyGradFn);
    }
  }
  if (impl->is_inference()) {
    kept.bits |= bit(LogBit::Inference);
  }
  if (impl->is_conj()) {
    kept.bits |= bit(LogBit::Conj);
  }
  if (impl->is_neg()) {
    kept.bits |= bit(LogBit::Neg);
  }
  out.kind = LogKind::Tensor;
  out.n = static_cast<std::uint32_t>(tensors_.size() - 1);
  values_.push_back(out);
}

bool OpLogged::call(
    std::int64_t index,
    const std::uintptr_t* args,
    std::size_t n_args,
    const std::uintptr_t* outs,
    std::size_t n_outs) noexcept {
  OpLogged record;
  try {
    record.head_.word = word();
    record.head_.flags |= flag(LogFlag::Call);
    LogValue which{};
    which.kind = LogKind::Int;
    which.i = index;
    record.values_.push_back(which);
    for (std::size_t i = 0; i < n_args + n_outs; i++) {
      if (i == n_args) {
        record.head_.args = static_cast<std::uint32_t>(record.values_.size());
      }
      // (By its type alone: no code of the program runs for the answer.)
      const at::Tensor* t = tensor_by_type(i < n_args ? args[i] : outs[i - n_args]);
      if (t == nullptr) {
        throw std::invalid_argument("no tensor");
      }
      record.tensor(*t);
    }
    if (n_outs == 0) {
      record.head_.args = static_cast<std::uint32_t>(record.values_.size());
    }
  } catch (...) {
    record.head_.flags |= flag(LogFlag::Unreadable);
  }
  return record.send();
}

bool OpLogged::send() noexcept {
  sent_ = true;
  bool taken = false;
  try {
    ::rust::Str name("vm::call");
    ::rust::Str overload("");
    if (op_ != nullptr) {
      name = ::rust::Str(op_->operator_name().name);
      overload = ::rust::Str(op_->operator_name().overload_name);
    }
    taken = on_oplog_op(
        name,
        overload,
        head_,
        ::rust::Slice<const LogValue>(values_.data(), values_.size()),
        ::rust::Slice<const LogTensor>(tensors_.data(), tensors_.size()),
        ::rust::Slice<const std::int64_t>(sizes_.data(), sizes_.size()),
        ::rust::Slice<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(text_.data()), text_.size()));
  } catch (...) {
    // A name that is no UTF-8: nobody took the record.
  }
  if (!taken) {
    for (const LogTensor& t : tensors_) {
      oplog_let_go(t);
    }
  }
  return taken;
}

bool oplog_call(
    std::int64_t index,
    const std::uintptr_t* args,
    std::size_t n_args,
    const std::uintptr_t* outs,
    std::size_t n_outs) noexcept {
  try {
    return OpLogged::call(index, args, n_args, outs, n_outs);
  } catch (...) {
    return false;
  }
}

std::uint64_t oplog_word() noexcept {
  try {
    return word();
  } catch (...) {
    return ~std::uint64_t(0);
  }
}

void oplog_let_go(const LogTensor& tensor) noexcept {
  try {
    if (tensor.weak != 0) {
      const WeakTensor gone = WeakTensor::reclaim(
          reinterpret_cast<c10::TensorImpl*>(tensor.weak));
    }
    if (tensor.storage != 0) {
      const WeakStorage gone = WeakStorage::reclaim(
          reinterpret_cast<c10::StorageImpl*>(tensor.storage));
    }
  } catch (...) {
    // Giving back a count runs no code that throws.
  }
}

std::uintptr_t oplog_alive(std::uintptr_t weak) noexcept {
  try {
    // The count stays the log's: taken to ask, and put back.
    WeakTensor held =
        WeakTensor::reclaim(reinterpret_cast<c10::TensorImpl*>(weak));
    c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> alive =
        held.lock();
    (void)held.release();
    if (!alive.defined()) {
      return 0;
    }
    PyObject* obj = THPVariable_Wrap(at::Tensor(std::move(alive)));
    if (obj == nullptr) {
      PyErr_Clear();
    }
    return reinterpret_cast<std::uintptr_t>(obj);
  } catch (...) {
    PyErr_Clear();
    return 0;
  }
}

std::uintptr_t oplog_object(
    std::uint8_t kind,
    std::uint32_t n,
    std::int64_t value) noexcept {
  try {
    PyObject* obj = nullptr;
    switch (static_cast<LogKind>(kind)) {
      case LogKind::Dtype:
        if (value >= 0 && value < static_cast<int>(at::ScalarType::NumOptions)) {
          obj = reinterpret_cast<PyObject*>(
              torch::getTHPDtype(static_cast<at::ScalarType>(value)));
          Py_XINCREF(obj);
        }
        break;
      case LogKind::Layout:
        if (value >= 0 && value < static_cast<int>(at::Layout::NumOptions)) {
          obj = reinterpret_cast<PyObject*>(
              torch::getTHPLayout(static_cast<at::Layout>(value)));
          Py_XINCREF(obj);
        }
        break;
      case LogKind::MemoryFormat:
        if (value >= 0 &&
            value < static_cast<int>(at::MemoryFormat::NumOptions)) {
          obj = torch::utils::getTHPMemoryFormat(
              static_cast<at::MemoryFormat>(value));
          Py_XINCREF(obj);
        }
        break;
      case LogKind::Device:
        obj = THPDevice_New(c10::Device(
            static_cast<c10::DeviceType>(n),
            static_cast<c10::DeviceIndex>(value)));
        break;
      default:
        break;
    }
    if (obj == nullptr) {
      PyErr_Clear();
    }
    return reinterpret_cast<std::uintptr_t>(obj);
  } catch (...) {
    PyErr_Clear();
    return 0;
  }
}

} // namespace torch::rust
