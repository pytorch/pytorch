#include <ATen/core/operator_name.h>
#include <ATen/cpu/Utils.h>
#include <ATen/native/CPUBlas.h>
#include <c10/core/Device.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/Stream.h>
#include <c10/util/Exception.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/stable/library.h>
#include <torch/library.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/from_blob.h>
#endif // AT_PER_OPERATOR_HEADERS
#include <ATen/Parallel.h>
#include <c10/util/irange.h>
#include <c10/util/python_stub.h>
#include <torch/csrc/PyObjectConversion.h>
#include <torch/csrc/shim_conversion_utils.h>
#include <torch/csrc/shim_exception_state.h>
#include <torch/csrc/stable/c/shim.h>

#include <cstring>
#include <iomanip>
#include <type_traits>

// The stable conversion currently uses c10::SymInt's data_ word directly.
// A representation change requires translation while preserving the stable ABI.
static_assert(
    sizeof(c10::SymInt) == sizeof(StableIValue) &&
        alignof(c10::SymInt) == alignof(int64_t) &&
        std::is_standard_layout_v<c10::SymInt>,
    "Update the stable SymInt conversion when c10::SymInt's layout changes");
static_assert(c10::SymInt::min_representable_int() == -(INT64_C(1) << 62));

// Transfers value's owned reference into the encoded word.
static int64_t symint_to_word(c10::SymInt value) {
  int64_t word;
  std::memcpy(&word, &value, sizeof(word));
  if (value.is_heap_allocated()) {
    std::move(value).release();
  }
  return word;
}

static void check_target_version(
    uint64_t extension_build_version,
    uint64_t extension_target_version) {
  TORCH_CHECK(
      extension_target_version != 0 &&
          extension_target_version <= extension_build_version,
      "extension_target_version must be <= extension_build_version and nonzero",
      " (target=0x",
      std::hex,
      std::setfill('0'),
      std::setw(16),
      extension_target_version,
      ", build=0x",
      std::setw(16),
      extension_build_version,
      ")");
}

AOTITorchError torch_new_list_reserve_size(size_t size, StableListHandle* ret) {
  auto list_ptr = std::make_unique<std::vector<StableIValue>>();
  list_ptr->reserve(size);
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *ret = list_pointer_to_list_handle(list_ptr.release()); });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_list_size(StableListHandle list_handle, size_t* size) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<StableIValue>* list = list_handle_to_list_pointer(list_handle);
    *size = list->size();
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_list_get_item(
    StableListHandle list_handle,
    size_t index,
    StableIValue* element) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<StableIValue>* list = list_handle_to_list_pointer(list_handle);
    *element = list->at(index);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_list_set_item(
    StableListHandle list_handle,
    size_t index,
    StableIValue element) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<StableIValue>* list = list_handle_to_list_pointer(list_handle);
    list->at(index) = element;
  });
}

AOTITorchError torch_list_push_back(
    StableListHandle list_handle,
    StableIValue element) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<StableIValue>* list = list_handle_to_list_pointer(list_handle);
    list->push_back(element);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_delete_list(StableListHandle list_handle) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<StableIValue>* list_ptr =
        list_handle_to_list_pointer(list_handle);
    delete list_ptr;
  });
}

static StableIValue from_ivalue(
    const c10::TypePtr& type,
    const c10::IValue& ivalue,
    uint64_t extension_build_version,
    uint64_t extension_target_version) {
  switch (type->kind()) {
    case c10::TypeKind::TensorType: {
      AtenTensorHandle ath = torch::aot_inductor::new_tensor_handle(
          std::move(const_cast<at::Tensor&>(ivalue.toTensor())));
      return torch::stable::detail::_from(ath, extension_build_version);
    }
    case c10::TypeKind::IntType: {
      return torch::stable::detail::_from(
          ivalue.toInt(), extension_build_version);
    }
    case c10::TypeKind::FloatType: {
      return torch::stable::detail::_from(
          ivalue.toDouble(), extension_build_version);
    }
    case c10::TypeKind::BoolType: {
      return torch::stable::detail::_from(
          ivalue.toBool(), extension_build_version);
    }
    case c10::TypeKind::ScalarTypeType: {
      return torch::stable::detail::_from(
          ivalue.toScalarType(), extension_build_version);
    }
    case c10::TypeKind::DeviceObjType: {
      // Pack device type and index into StableIValue in platform-independent
      // format Lower 32 bits = device index, upper 32 bits = device type
      const auto& device = ivalue.toDevice();
      uint64_t device_index_bits =
          static_cast<uint64_t>(static_cast<uint32_t>(device.index()));
      uint64_t device_type_bits =
          static_cast<uint64_t>(static_cast<int8_t>(device.type())) << 32;
      return device_index_bits | device_type_bits;
    }
    case c10::TypeKind::LayoutType: {
      return torch::stable::detail::_from(
          ivalue.toLayout(), extension_build_version);
    }
    case c10::TypeKind::MemoryFormatType: {
      return torch::stable::detail::_from(
          ivalue.toMemoryFormat(), extension_build_version);
    }
    case c10::TypeKind::GeneratorType: {
      // Steal the Generator out of the IValue (an about-to-be-destroyed
      // temporary at every call site) to avoid a refcount bump, mirroring the
      // TensorType case above.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      c10::IValue& mutable_ivalue = const_cast<c10::IValue&>(ivalue);
      AtenGeneratorHandle generator =
          torch::aot_inductor::generator_pointer_to_generator_handle(
              new at::Generator(std::move(mutable_ivalue).toGenerator()));
      return torch::stable::detail::_from(generator, extension_build_version);
    }
    case c10::TypeKind::OptionalType: {
      auto inner_type = type->castRaw<at::OptionalType>()->getElementType();

      // ideally, if we had the C++ type corresponding to inner_type, which we
      // will denote as inner_type::t (does not actually exist), we would be
      // able to follow the patterned semantic of every other case here in one
      // line:
      //
      // return
      // torch::stable::detail::from<std::optional<inner_type::t>>(ivalue.toInnerTypeT()));
      //
      // BUT we do NOT have that type inner_type::t readily available, so we
      // will manually unwrap and recursively call. This implementation MUST
      // be kept in sync with torch::stable::detail::from<std::optional<T>>
      // function in torch/csrc/stable/stableivalue_conversions.h
      if (ivalue.isNone()) {
        return torch::stable::detail::_from(
            std::nullopt, extension_build_version);
      }
      const StableIValue value = from_ivalue(
          inner_type,
          ivalue,
          extension_build_version,
          extension_target_version);
      StableIValue* sivp = nullptr;
      TORCH_ERROR_CODE_CHECK(torch_new_stable_ivalue(&sivp));
      *sivp = value;
      return torch::stable::detail::_from(sivp, extension_build_version);
    }
    case c10::TypeKind::ListType: {
      auto inner_type = type->castRaw<c10::ListType>()->getElementType();
      auto ivalue_list = ivalue.toList();
      auto stableivalue_list = std::make_unique<std::vector<StableIValue>>();
      stableivalue_list->reserve(ivalue_list.size());
      for (const auto& elem : ivalue_list) {
        stableivalue_list->emplace_back(from_ivalue(
            inner_type,
            elem,
            extension_build_version,
            extension_target_version));
      }
      return torch::stable::detail::_from(
          list_pointer_to_list_handle(stableivalue_list.release()),
          extension_build_version);
    }
    case c10::TypeKind::StringType: {
      return torch::stable::detail::_from(
          ivalue.toStringRef(), extension_build_version);
    }
    case c10::TypeKind::SymIntType: {
      if (extension_target_version < TORCH_VERSION_2_16_0) {
        return torch::stable::detail::_from(
            ivalue.toInt(), extension_build_version);
      }
      // List elements can alias a native caller's storage; acquire a reference
      // rather than consuming the borrowed IValue.
      return torch::stable::detail::_from(
          symint_to_word(ivalue.toSymInt()), extension_build_version);
    }
    default: {
      TORCH_CHECK(
          false,
          "Not yet supported conversion from IValue to StableIValue for schema type: ",
          type->str());
    }
  }
}

static c10::IValue to_ivalue(
    const c10::TypePtr& type,
    const StableIValue stable_ivalue,
    uint64_t extension_build_version,
    uint64_t extension_target_version) {
  switch (type->kind()) {
    case c10::TypeKind::TensorType: {
      // unique_ptr frees the owning handle; we move the Tensor into the IValue
      // (stealing its TensorImpl ref) instead of copying it.
      std::unique_ptr<at::Tensor> tensor(
          torch::aot_inductor::tensor_handle_to_tensor_pointer(
              torch::stable::detail::_to<AtenTensorHandle>(
                  stable_ivalue, extension_build_version)));
      return c10::IValue(std::move(*tensor));
    }
    case c10::TypeKind::IntType: {
      return c10::IValue(torch::stable::detail::_to<int64_t>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::FloatType: {
      return c10::IValue(torch::stable::detail::_to<double>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::BoolType: {
      return c10::IValue(torch::stable::detail::_to<bool>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::ScalarTypeType: {
      return c10::IValue(torch::stable::detail::_to<c10::ScalarType>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::DeviceObjType: {
      // Unpack device type and index from StableIValue
      // Lower 32 bits = device index, upper 32 bits = device type
      int32_t device_index = static_cast<int32_t>(
          static_cast<uint32_t>(stable_ivalue & 0xFFFFFFFF));
      c10::DeviceType device_type =
          static_cast<c10::DeviceType>(static_cast<int8_t>(
              static_cast<uint32_t>((stable_ivalue >> 32) & 0xFFFFFFFF)));
      TORCH_CHECK(
          device_index >= std::numeric_limits<int8_t>::min() &&
              device_index <= std::numeric_limits<int8_t>::max(),
          "Device index ",
          device_index,
          " is out of range for int8_t [",
          static_cast<int>(std::numeric_limits<int8_t>::min()),
          ", ",
          static_cast<int>(std::numeric_limits<int8_t>::max()),
          "]");
      return c10::IValue(
          c10::Device(device_type, static_cast<int8_t>(device_index)));
    }
    case c10::TypeKind::LayoutType: {
      return c10::IValue(torch::stable::detail::_to<c10::Layout>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::MemoryFormatType: {
      return c10::IValue(torch::stable::detail::_to<c10::MemoryFormat>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::GeneratorType: {
      // unique_ptr frees the owning handle; we move the Generator into the
      // IValue (stealing its GeneratorImpl ref) instead of copying it.
      std::unique_ptr<at::Generator> generator(
          torch::aot_inductor::generator_handle_to_generator_pointer(
              torch::stable::detail::_to<AtenGeneratorHandle>(
                  stable_ivalue, extension_build_version)));
      return c10::IValue(std::move(*generator));
    }
    case c10::TypeKind::OptionalType: {
      auto inner_type = type->castRaw<at::OptionalType>()->getElementType();

      // ideally, if we had the C++ type corresponding to inner_type, which we
      // will denote as inner_type::t (does not actually exist), we would be
      // able to follow the patterned semantic of every other case here in one
      // line:
      //
      // return
      // c10::IValue(torch::stable::detail::to<std::optional<inner_type::t>>(stable_ivalue));
      //
      // BUT we do NOT have that type inner_type::t readily available, so we
      // will manually unwrap and recursively call. This implementation MUST
      // be kept in sync with the torch::stable::detail::_to<T> function in
      // torch/csrc/stable/library.h
      if (stable_ivalue ==
          torch::stable::detail::_from(std::nullopt, extension_build_version)) {
        return c10::IValue();
      }
      StableIValue* sivp = torch::stable::detail::_to<StableIValue*>(
          stable_ivalue, extension_build_version);
      auto ival = to_ivalue(
          inner_type, *sivp, extension_build_version, extension_target_version);
      TORCH_ERROR_CODE_CHECK(torch_delete_stable_ivalue(sivp));
      return ival;
    }
    case c10::TypeKind::ListType: {
      auto inner_type = type->castRaw<c10::ListType>()->getElementType();
      auto list_handle = torch::stable::detail::_to<StableListHandle>(
          stable_ivalue, extension_build_version);
      std::vector<StableIValue>* stableivalue_list =
          list_handle_to_list_pointer(list_handle);
      auto ivalue_list = c10::impl::GenericList(inner_type);
      ivalue_list.reserve(stableivalue_list->size());
      for (const auto& elem : *stableivalue_list) {
        ivalue_list.emplace_back(to_ivalue(
            inner_type,
            elem,
            extension_build_version,
            extension_target_version));
      }
      TORCH_ERROR_CODE_CHECK(torch_delete_list(list_handle));
      return ivalue_list;
    }
    case c10::TypeKind::StringType: {
      return c10::IValue(torch::stable::detail::_to<std::string>(
          stable_ivalue, extension_build_version));
    }
    case c10::TypeKind::SymIntType: {
      auto word = torch::stable::detail::_to<int64_t>(
          stable_ivalue, extension_build_version);
      if (extension_target_version < TORCH_VERSION_2_16_0) {
        // Numeric input, not an owning word. IValue's toSymInt uses the
        // checked constructor, including for integers below -2^62.
        return c10::IValue(word);
      }
      return c10::IValue(c10::SymInt(c10::SymInt::UNCHECKED, word));
    }
    default: {
      TORCH_CHECK(
          false,
          "Not yet supported conversion from StableIValue to IValue for schema type: ",
          type->str());
    }
  }
}

class StableIValueBoxedKernel : public c10::OperatorKernel {
 public:
  StableIValueBoxedKernel(
      void (*fn)(StableIValue*, uint64_t, uint64_t),
      uint64_t extension_build_version,
      uint64_t extension_target_version)
      : fn_(fn),
        extension_build_version_(extension_build_version),
        extension_target_version_(extension_target_version) {}

  void operator()(
      const c10::OperatorHandle& op,
      c10::DispatchKeySet /*keyset*/,
      torch::jit::Stack* stack) {
    const auto& schema = op.schema();
    const auto num_returns = schema.returns().size();
    const auto num_arguments = schema.arguments().size();

    auto ministack =
        std::make_unique<StableIValue[]>(std::max(num_arguments, num_returns));

    for (const auto idx : c10::irange(num_arguments)) {
      const auto ministack_idx = num_arguments - idx - 1;
      const c10::TypePtr& arg_type =
          schema.arguments()[ministack_idx].real_type();
      ministack[ministack_idx] = from_ivalue(
          arg_type,
          torch::jit::pop(stack),
          extension_build_version_,
          extension_target_version_);
    }

    // boxed function is going to take a stack of StableIValues, cast them to
    // our schema values, and run the function and modify the StableIValue stack
    fn_(ministack.get(), num_arguments, num_returns);

    // read the output from the end of the stack and wrap that back into
    // IValue from StableIValue
    for (const auto idx : c10::irange(num_returns)) {
      const c10::TypePtr& ret_type = schema.returns()[idx].real_type();
      torch::jit::push(
          stack,
          to_ivalue(
              ret_type,
              ministack[idx],
              extension_build_version_,
              extension_target_version_));
    }
  }

 private:
  void (*fn_)(StableIValue*, uint64_t, uint64_t);
  uint64_t extension_build_version_;
  // Zero denotes an original API without explicit target metadata.
  uint64_t extension_target_version_;
};

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_library_impl(
    TorchLibraryHandle self,
    const char* name,
    void (*fn)(StableIValue*, uint64_t, uint64_t)) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    reinterpret_cast<torch::Library*>(self)->impl(
        name,
        torch::CppFunction::makeFromBoxedFunctor(
            std::make_unique<StableIValueBoxedKernel>(
                fn, TORCH_ABI_VERSION, 0)));
  });
}

// Helper function to parse device string using c10::Device
// Returns device type and index
AOTI_TORCH_EXPORT AOTITorchError torch_parse_device_string(
    const char* device_string,
    uint32_t* out_device_type,
    int32_t* out_device_index) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    c10::Device device{std::string(device_string)};
    *out_device_type = static_cast<uint32_t>(device.type());
    *out_device_index = static_cast<int32_t>(device.index());
  });
}

// Version-aware variant of aoti_torch_library_impl that takes an
// extension_build_version parameter for backward compatibility
AOTI_TORCH_EXPORT AOTITorchError torch_library_impl(
    TorchLibraryHandle self,
    const char* name,
    void (*fn)(StableIValue*, uint64_t, uint64_t),
    uint64_t extension_build_version) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    reinterpret_cast<torch::Library*>(self)->impl(
        name,
        torch::CppFunction::makeFromBoxedFunctor(
            std::make_unique<StableIValueBoxedKernel>(
                fn, extension_build_version, 0)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_library_impl_v2(
    TorchLibraryHandle self,
    const char* name,
    void (*fn)(StableIValue*, uint64_t, uint64_t),
    uint64_t extension_build_version,
    uint64_t extension_target_version) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    check_target_version(extension_build_version, extension_target_version);
    reinterpret_cast<torch::Library*>(self)->impl(
        name,
        torch::CppFunction::makeFromBoxedFunctor(
            std::make_unique<StableIValueBoxedKernel>(
                fn, extension_build_version, extension_target_version)));
  });
}

// Schema Adapter Infrastructure
// SchemaAdapterRegistry contains the adapters registered via
// register_schema_adapter that define how to convert the StableIValue argument
// stack to an IValue stack when changes are made to the schema of an ATen
// function. Both torch_call_dispatcher and torch_call_dispatcher_v2 use these
// schema adapters.

// Currently this only adapts the argument stack.
// C++ default argument resolution will happen at compile time in the
// torch/csrc/stable/ops.h header, so extensions always pass complete argument
// lists for the version they build against's schema. As such, you would need
// these adapters for when a new argument is added to the schema, the schema
// is reordered, or an argument changes type.
//
// This is not declared in the stable shim.h.
// Thus, we **do not make any guarantees that the signature of this will not
// change**. If there is a need to define similar infrastructure for the returns
// of an aten function we can update this.

namespace {
using SchemaAdapterFn = std::function<torch::jit::Stack(
    const c10::FunctionSchema& current_schema,
    const StableIValue* extension_stack,
    uint64_t extension_build_version,
    uint64_t extension_target_version)>;

// Global registry for schema adapters
class SchemaAdapterRegistry {
 private:
  std::unordered_map<
      c10::OperatorName,
      std::vector<std::pair<uint64_t, SchemaAdapterFn>>>
      adapters_;

 public:
  static SchemaAdapterRegistry& instance() {
    static SchemaAdapterRegistry registry;
    return registry;
  }

  void register_adapter(
      const c10::OperatorName& op_name,
      uint64_t
          applies_to_versions_below, // versions below this need the adapter
      SchemaAdapterFn adapter) {
    adapters_[op_name].emplace_back(applies_to_versions_below, adapter);
    // Sort by version ascending - this allows us to find the first (most
    // specific) match
    std::sort(
        adapters_[op_name].begin(),
        adapters_[op_name].end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
  }

  std::optional<SchemaAdapterFn> get_adapter(
      const c10::OperatorName& op_name,
      uint64_t extension_version) {
    auto it = adapters_.find(op_name);
    if (it == adapters_.end())
      return std::nullopt;

    // Find the first adapter that applies (most specific due to ascending sort)
    for (const auto& [applies_to_versions_below, adapter] : it->second) {
      if (extension_version < applies_to_versions_below) {
        return adapter;
      }
    }
    return std::nullopt;
  }
};

// Internal API for registering adapters that define how to convert the
// StableIValue  **argument** stack to an IValue stack when changes are
// made to the schema of a function. Pass the namespace-qualified op_name
// without an overload suffix (e.g. "aten::sort") and the overload_name
// separately (e.g. "stable", or "" for the default).
// For that exact overload, lookup selects the adapter with the lowest
// applies_to_versions_below greater than extension_build_version.
[[maybe_unused]] AOTITorchError register_schema_adapter(
    const char* op_name,
    const char* overload_name,
    uint64_t applies_to_versions_below,
    SchemaAdapterFn adapter_fn) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto& registry = SchemaAdapterRegistry::instance();
    registry.register_adapter(
        {op_name, overload_name},
        applies_to_versions_below,
        std::move(adapter_fn));
  });
}

} // namespace

// Register schema adapters at library load time.
// This demonstrates the adapter registration pattern (internal use only)
static AOTITorchError _register_adapters() {
  // ** Schema adapters should be registered here**
  // See https://github.com/pytorch/pytorch/pull/206847 for a worked example of
  // build-based schema adaptation. Pass the overload separately as shown below.
  //
  // if (auto err = register_schema_adapter(
  //         "aten::your_op",
  //         "", // default overload
  //         VERSION_FOO, // applies to versions < VERSION_FOO
  //         adapt_v1_to_vfoo)) {
  //   return err;
  // }
  return AOTI_TORCH_SUCCESS;
}

// Static initialization to automatically register schema adapters
static struct AdapterInitializer {
  AdapterInitializer() {
    // Register the adapters when the library loads
    _register_adapters();
  }
} adapter_initializer;

// Original C entrypoints pass 0 for an unknown extension target, preserving
// their original conversion contract. V2 callers must supply a nonzero target.
static void call_dispatcher(
    const char* opName,
    const char* overloadName,
    StableIValue* stack,
    uint64_t extension_build_version,
    uint64_t extension_target_version,
    bool use_schema_adapters) {
  const auto op =
      c10::Dispatcher::singleton().findSchemaOrThrow(opName, overloadName);
  const auto& schema = op.schema();
  const auto num_returns = schema.returns().size();
  const auto num_arguments = schema.arguments().size();

  torch::jit::Stack ivalue_stack;
  // Check if we need an adapter for this operation
  auto adapter = use_schema_adapters
      ? SchemaAdapterRegistry::instance().get_adapter(
            op.operator_name(), extension_build_version)
      : std::nullopt;
  if (adapter) {
    // Use adapter to create IValue stack
    ivalue_stack = (*adapter)(
        schema, stack, extension_build_version, extension_target_version);
  } else {
    // No adapter needed - convert directly using the current schema.
    // we will only need max(num_args, num_returns)
    ivalue_stack.reserve(std::max(num_arguments, num_returns));

    // convert StableIValue stack to c10::IValue stack
    for (const auto idx : c10::irange(num_arguments)) {
      auto stable_ivalue = stack[idx];
      auto arg_type = schema.arguments()[idx].real_type();
      torch::jit::push(
          ivalue_stack,
          to_ivalue(
              arg_type,
              stable_ivalue,
              extension_build_version,
              extension_target_version));
    }
  }

  op.callBoxed(ivalue_stack);

  // there should then be num_returns IValues on the stack, which
  // we will convert to StableIValue and repopulate user input stack
  for (const auto idx : c10::irange(num_returns)) {
    const auto stack_idx = num_returns - idx - 1;
    const c10::TypePtr& ret_type = schema.returns()[idx].real_type();
    stack[stack_idx] = from_ivalue(
        ret_type,
        torch::jit::pop(ivalue_stack),
        extension_build_version,
        extension_target_version);
  }
}

AOTITorchError aoti_torch_call_dispatcher(
    const char* opName,
    const char* overloadName,
    StableIValue* stack) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    call_dispatcher(opName, overloadName, stack, TORCH_ABI_VERSION, 0, false);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_call_dispatcher(
    const char* opName,
    const char* overloadName,
    StableIValue* stack,
    // version of stable headers used to build the extension: necessary for
    // applying schema adapters
    uint64_t extension_build_version) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    call_dispatcher(
        opName, overloadName, stack, extension_build_version, 0, true);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_call_dispatcher_v2(
    const char* opName,
    const char* overloadName,
    StableIValue* stack,
    uint64_t extension_build_version,
    uint64_t extension_target_version) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    check_target_version(extension_build_version, extension_target_version);
    call_dispatcher(
        opName,
        overloadName,
        stack,
        extension_build_version,
        extension_target_version,
        true);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_parallel_for(
    int64_t begin,
    int64_t end,
    int64_t grain_size,
    ParallelFunc func,
    void* ctx) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::parallel_for(
        begin, end, grain_size, [func, ctx](int64_t begin, int64_t end) {
          func(begin, end, ctx);
        });
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_get_thread_idx(uint32_t* out_thread_idx) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *out_thread_idx = static_cast<uint32_t>(at::get_thread_num()); });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_get_num_threads(uint32_t* out_num_threads) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *out_num_threads = static_cast<uint32_t>(at::get_num_threads()); });
}

static const c10::IValue* find_cpu_capability(const char* key) {
  // Capture the capability map on the first lookup.
  static const auto capabilities = at::cpu::get_cpu_capabilities();
  const auto it = capabilities.find(key);
  return it == capabilities.end() ? nullptr : &it->second;
}

AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_int(
    const char* key,
    int64_t* ret_value,
    bool* ret_key_exists) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto* value = find_cpu_capability(key);
    if (value) {
      TORCH_CHECK_TYPE(
          value->isInt(),
          "CPU capability '",
          key,
          "' has type ",
          value->tagKind(),
          ", expected Int");
      *ret_value = value->toInt();
    }
    *ret_key_exists = value != nullptr;
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_string(
    const char* key,
    const char** ret_value,
    bool* ret_key_exists) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto* value = find_cpu_capability(key);
    if (value) {
      TORCH_CHECK_TYPE(
          value->isString(),
          "CPU capability '",
          key,
          "' has type ",
          value->tagKind(),
          ", expected String");
      *ret_value = value->toStringRef().c_str();
    }
    *ret_key_exists = value != nullptr;
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_bool(
    const char* key,
    bool* ret_value,
    bool* ret_key_exists) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto* value = find_cpu_capability(key);
    if (value) {
      TORCH_CHECK_TYPE(
          value->isBool(),
          "CPU capability '",
          key,
          "' has type ",
          value->tagKind(),
          ", expected Bool");
      *ret_value = value->toBool();
    }
    *ret_key_exists = value != nullptr;
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_get_const_data_ptr(AtenTensorHandle tensor, const void** ret_data_ptr) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_data_ptr = t->const_data_ptr();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_get_mutable_data_ptr(AtenTensorHandle tensor, void** ret_data_ptr) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_data_ptr = t->mutable_data_ptr();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_new_string_handle(const char* data, size_t length, StringHandle* handle) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto str_ptr = new std::string(data, length);
    *handle = reinterpret_cast<StringHandle>(str_ptr);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_delete_string(StringHandle handle) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto str_ptr = reinterpret_cast<std::string*>(handle);
    delete str_ptr;
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_string_length(StringHandle handle, size_t* length) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto str_ptr = reinterpret_cast<std::string*>(handle);
    *length = str_ptr->length();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_string_c_str(StringHandle handle, const char** data) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto str_ptr = reinterpret_cast<std::string*>(handle);
    *data = str_ptr->c_str();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_set_requires_grad(AtenTensorHandle tensor, bool requires_grad) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    t->set_requires_grad(requires_grad);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_has_storage(AtenTensorHandle tensor, bool* ret_has_storage) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_has_storage = t->has_storage();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_is_conj(AtenTensorHandle tensor, bool* ret_is_conj) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_is_conj = t->is_conj();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_is_neg(AtenTensorHandle tensor, bool* ret_is_neg) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_is_neg = t->is_neg();
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_is_inference(AtenTensorHandle tensor, bool* ret_is_inference) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Tensor* t =
        torch::aot_inductor::tensor_handle_to_tensor_pointer(tensor);
    *ret_is_inference = t->is_inference();
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_create_inference_mode_guard(
    bool enabled,
    InferenceModeGuardHandle* ret_guard) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    *ret_guard = reinterpret_cast<InferenceModeGuardHandle>(
        new c10::InferenceMode(enabled));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_delete_inference_mode_guard(InferenceModeGuardHandle guard) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { delete reinterpret_cast<c10::InferenceMode*>(guard); });
}

// This reads a thread-local flag and is not expected to throw.
AOTI_TORCH_EXPORT bool torch_is_inference_mode_enabled() {
  return c10::InferenceMode::is_enabled();
}

// Python interop conversions. These are the only stable
// shims that need functionality from libtorch_python; they reach it through a
// vtable that libtorch_python registers at load time
// (torch::detail::PyObjectConversion*).
// If libtorch_python is not loaded the call raises a clear error. PyObject*
// crosses the ABI as an opaque void* so this stays free of Python.h.
AOTI_TORCH_EXPORT AOTITorchError
torch_is_tensor_pyobject(void* py_obj, bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().is_tensor_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_tensor_from_pyobject(void* py_obj, AtenTensorHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    // AtenTensorHandle is confined to this shim boundary; the conversion vtable
    // works in at::Tensor. Wrap the result into a new owning handle here.
    *ret = torch::aot_inductor::new_tensor_handle(
        torch::detail::getPyObjectConversionImpl().tensor_from_pyobject(
            static_cast<PyObject*>(py_obj)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_tensor_to_pyobject(AtenTensorHandle ath, void* py_type, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ath != nullptr, "ath must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    // py_type is really a PyTypeObject*, which libtorch can't name. A
    // PyTypeObject is a PyObject, so it crosses as PyObject* and
    // libtorch_python casts it back.
    *ret = torch::detail::getPyObjectConversionImpl().tensor_to_pyobject(
        *torch::aot_inductor::tensor_handle_to_tensor_pointer(ath),
        static_cast<PyObject*>(py_type));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_dtype_from_pyobject(void* py_obj, int32_t* ret_dtype) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret_dtype != nullptr, "ret_dtype must not be null");
    // The dtype code crossing the ABI is the c10::ScalarType enum value, the
    // same encoding as aoti_torch_dtype_*().
    *ret_dtype = static_cast<int32_t>(
        torch::detail::getPyObjectConversionImpl().dtype_from_pyobject(
            static_cast<PyObject*>(py_obj)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_dtype_to_pyobject(int32_t dtype, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    TORCH_CHECK(
        dtype >= 0 && dtype < static_cast<int32_t>(c10::ScalarType::NumOptions),
        "torch_dtype_to_pyobject: invalid dtype code ",
        dtype);
    *ret = torch::detail::getPyObjectConversionImpl().dtype_to_pyobject(
        static_cast<c10::ScalarType>(dtype));
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_device_from_pyobject(
    void* py_obj,
    int32_t* ret_device_type,
    int32_t* ret_device_index) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret_device_type != nullptr, "ret_device_type must not be null");
    TORCH_CHECK(
        ret_device_index != nullptr, "ret_device_index must not be null");
    // device_type uses the same encoding as aoti_torch_device_type_*().
    const at::Device device =
        torch::detail::getPyObjectConversionImpl().device_from_pyobject(
            static_cast<PyObject*>(py_obj));
    *ret_device_type = static_cast<int32_t>(device.type());
    *ret_device_index = static_cast<int32_t>(device.index());
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_device_to_pyobject(
    int32_t device_type,
    int32_t device_index,
    void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    TORCH_CHECK(
        device_type >= 0 && device_type < c10::COMPILE_TIME_MAX_DEVICE_TYPES,
        "torch_device_to_pyobject: invalid device type ",
        device_type);
    TORCH_CHECK(
        device_index >= -1 &&
            device_index <= std::numeric_limits<c10::DeviceIndex>::max(),
        "torch_device_to_pyobject: device index ",
        device_index,
        " is out of range");
    *ret = torch::detail::getPyObjectConversionImpl().device_to_pyobject(
        at::Device(
            static_cast<c10::DeviceType>(device_type),
            static_cast<c10::DeviceIndex>(device_index)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_layout_from_pyobject(void* py_obj, int32_t* ret_layout) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret_layout != nullptr, "ret_layout must not be null");
    // The layout code crossing the ABI is the c10::Layout enum value, the same
    // encoding as aoti_torch_layout_*().
    *ret_layout = static_cast<int32_t>(
        torch::detail::getPyObjectConversionImpl().layout_from_pyobject(
            static_cast<PyObject*>(py_obj)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_layout_to_pyobject(int32_t layout, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    TORCH_CHECK(
        layout >= 0 && layout < static_cast<int32_t>(c10::Layout::NumOptions),
        "torch_layout_to_pyobject: invalid layout code ",
        layout);
    *ret = torch::detail::getPyObjectConversionImpl().layout_to_pyobject(
        static_cast<c10::Layout>(layout));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_memory_format_from_pyobject(void* py_obj, int32_t* ret_memory_format) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(
        ret_memory_format != nullptr, "ret_memory_format must not be null");
    // The memory format code crossing the ABI is the c10::MemoryFormat enum
    // value, the same encoding as aoti_torch_memory_format_*().
    *ret_memory_format = static_cast<int32_t>(
        torch::detail::getPyObjectConversionImpl().memory_format_from_pyobject(
            static_cast<PyObject*>(py_obj)));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_memory_format_to_pyobject(int32_t memory_format, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    TORCH_CHECK(
        memory_format >= 0 &&
            memory_format < static_cast<int32_t>(c10::MemoryFormat::NumOptions),
        "torch_memory_format_to_pyobject: invalid memory format code ",
        memory_format);
    *ret = torch::detail::getPyObjectConversionImpl().memory_format_to_pyobject(
        static_cast<c10::MemoryFormat>(memory_format));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_bool_from_pyobject(void* py_obj, bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().bool_from_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_bool_to_pyobject(bool value, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().bool_to_pyobject(value);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_int64_from_pyobject(void* py_obj, int64_t* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().int64_from_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_int64_to_pyobject(int64_t value, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().int64_to_pyobject(value);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_double_from_pyobject(void* py_obj, double* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().double_from_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_double_to_pyobject(double value, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().double_to_pyobject(value);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_string_from_pyobject(void* py_obj, StringHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = reinterpret_cast<StringHandle>(new std::string(
        torch::detail::getPyObjectConversionImpl().string_from_pyobject(
            static_cast<PyObject*>(py_obj))));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_string_to_pyobject(const char* data, size_t length, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(
        data != nullptr || length == 0,
        "data must not be null unless length is 0");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().string_to_pyobject(
        std::string_view(data, length));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_is_none_pyobject(void* py_obj, bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().is_none_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_new_none_pyobject(void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().new_none_pyobject();
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_decref_pyobject(void* py_obj) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    torch::detail::getPyObjectConversionImpl().decref_pyobject(
        static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_sequence_size_pyobject(void* py_obj, size_t* ret_size) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret_size != nullptr, "ret_size must not be null");
    *ret_size =
        torch::detail::getPyObjectConversionImpl().sequence_size_pyobject(
            static_cast<PyObject*>(py_obj));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_sequence_get_item_pyobject(void* py_obj, size_t index, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret =
        torch::detail::getPyObjectConversionImpl().sequence_get_item_pyobject(
            static_cast<PyObject*>(py_obj), index);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_new_list_pyobject(void* const* items, size_t length, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(
        items != nullptr || length == 0,
        "items must not be null unless length is 0");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().new_list_pyobject(
        reinterpret_cast<PyObject* const*>(items), length);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_generator_from_pyobject(void* py_obj, AtenGeneratorHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(py_obj != nullptr, "py_obj must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    // Copying the at::Generator shares its GeneratorImpl (RNG state).
    *ret = torch::aot_inductor::generator_pointer_to_generator_handle(
        new at::Generator(
            torch::detail::getPyObjectConversionImpl().generator_from_pyobject(
                static_cast<PyObject*>(py_obj))));
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_generator_to_pyobject(AtenGeneratorHandle generator, void** ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    TORCH_CHECK(generator != nullptr, "generator must not be null");
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = torch::detail::getPyObjectConversionImpl().generator_to_pyobject(
        *torch::aot_inductor::generator_handle_to_generator_pointer(generator));
  });
}

// Most other dtypes defined in torch/csrc/inductor/aoti_torch/shim_common.cpp
#define TORCH_DTYPE_IMPL(dtype, stype)                    \
  AOTI_TORCH_EXPORT int32_t torch_dtype_##dtype() {       \
    return (int32_t)torch::headeronly::ScalarType::stype; \
  }

TORCH_DTYPE_IMPL(float8_e8m0fnu, Float8_e8m0fnu)
TORCH_DTYPE_IMPL(float4_e2m1fn_x2, Float4_e2m1fn_x2)

#undef TORCH_DTYPE_IMPL

AOTI_TORCH_EXPORT AOTITorchError torch_from_blob(
    void* data,
    int64_t ndim,
    const int64_t* sizes_ptr,
    const int64_t* strides_ptr,
    int64_t storage_offset,
    int32_t dtype,
    int32_t device_type,
    int32_t device_index,
    AtenTensorHandle* ret_new_tensor,
    int32_t layout,
    const uint8_t* opaque_metadata,
    int64_t opaque_metadata_size,
    void (*deleter_callback)(void* data, void* ctx),
    void* deleter_ctx) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    c10::IntArrayRef sizes(sizes_ptr, ndim);
    c10::IntArrayRef strides(strides_ptr, ndim);
    c10::Device device(static_cast<c10::DeviceType>(device_type), device_index);
    c10::TensorOptions options = c10::TensorOptions().device(device).dtype(
        static_cast<c10::ScalarType>(dtype));
    at::Tensor tensor;
    if (data != nullptr) {
      if (deleter_callback != nullptr) {
        auto wrapped_deleter = [deleter_callback, deleter_ctx](void* data) {
          deleter_callback(data, deleter_ctx);
        };
        tensor = at::for_blob(data, sizes)
                     .strides(strides)
                     .storage_offset(storage_offset)
                     .deleter(wrapped_deleter)
                     .options(options)
                     .make_tensor();
      } else {
        tensor = at::for_blob(data, sizes)
                     .strides(strides)
                     .storage_offset(storage_offset)
                     .options(options)
                     .make_tensor();
      }
    } else {
      tensor = at::empty_strided(sizes, strides, options);
    }
    *ret_new_tensor = torch::aot_inductor::new_tensor_handle(std::move(tensor));
  });
}

// Tag getter shims — see torch/csrc/stable/c/shim.h
#define TORCH_TAG_IMPL(name, enum_val) \
  int32_t torch_tag_##name() {         \
    return (int32_t)at::Tag::enum_val; \
  }

TORCH_TAG_IMPL(core, core)
TORCH_TAG_IMPL(cudagraph_unsafe, cudagraph_unsafe)
TORCH_TAG_IMPL(data_dependent_output, data_dependent_output)
TORCH_TAG_IMPL(dynamic_output_shape, dynamic_output_shape)
TORCH_TAG_IMPL(flexible_layout, flexible_layout)
TORCH_TAG_IMPL(generated, generated)
TORCH_TAG_IMPL(inplace_view, inplace_view)
TORCH_TAG_IMPL(maybe_aliasing_or_mutating, maybe_aliasing_or_mutating)
TORCH_TAG_IMPL(needs_contiguous_strides, needs_contiguous_strides)
TORCH_TAG_IMPL(needs_exact_strides, needs_exact_strides)
TORCH_TAG_IMPL(needs_fixed_stride_order, needs_fixed_stride_order)
TORCH_TAG_IMPL(nondeterministic_bitwise, nondeterministic_bitwise)
TORCH_TAG_IMPL(nondeterministic_seeded, nondeterministic_seeded)
TORCH_TAG_IMPL(out_variant, out_variant)
TORCH_TAG_IMPL(pointwise, pointwise)
TORCH_TAG_IMPL(pt2_compliant_tag, pt2_compliant_tag)
TORCH_TAG_IMPL(reduction, reduction)
TORCH_TAG_IMPL(view_copy, view_copy)
#undef TORCH_TAG_IMPL

AOTI_TORCH_EXPORT AOTITorchError torch_library_def_with_tags(
    TorchLibraryHandle self,
    const char* schema,
    const int32_t* tags,
    int32_t num_tags) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    std::vector<at::Tag> tag_vec;
    tag_vec.reserve(num_tags);
    for (const auto i : c10::irange(num_tags)) {
      tag_vec.push_back(static_cast<at::Tag>(tags[i]));
    }
    reinterpret_cast<torch::Library*>(self)->def(
        torch::schema(schema), tag_vec, torch::_RegisterOrVerify::REGISTER);
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_library_set_python_module(
    TorchLibraryHandle self,
    const char* pymodule,
    const char* context) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    reinterpret_cast<torch::Library*>(self)->set_python_module(
        pymodule, context);
  });
}

AOTITorchError torch_new_stable_ivalue(StableIValue** ret_value) {
  // Check if ret_value can be dereferenced, if not it is a failure.
  if (ret_value == nullptr) {
    return AOTI_TORCH_FAILURE;
  }
  // Ensure the ret_value is set to a nullptr in case the allocation fails.
  *ret_value = nullptr;

  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *ret_value = new StableIValue(0); });
}

AOTITorchError torch_delete_stable_ivalue(StableIValue* value) {
  if (value == nullptr) {
    // Freeing a nullptr is invalid.
    return AOTI_TORCH_FAILURE;
  } else {
    delete value;
    return AOTI_TORCH_SUCCESS;
  }
}

AOTITorchError torch_symint_from_int(int64_t value, int64_t* ret_word) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *ret_word = symint_to_word(c10::SymInt(value)); });
}

// Turn a borrowed word into a temporary owner before calling into the node.
static c10::SymInt copy_symint_from_word(int64_t word) {
  auto value = c10::SymInt(c10::SymInt::UNCHECKED, word);
  if (value.is_heap_allocated()) {
    c10::raw::intrusive_ptr::incref(value.toSymNodeImplUnowned());
  }
  return value;
}

AOTITorchError torch_symint_guard_int(
    int64_t word,
    const char* file,
    int64_t line,
    int64_t* ret_value) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { *ret_value = copy_symint_from_word(word).guard_int(file, line); });
}

AOTITorchError torch_symint_maybe_as_int(
    int64_t word,
    int64_t* ret_value,
    bool* ret_has_value) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto value = copy_symint_from_word(word).maybe_as_int();
    if (value) {
      *ret_value = *value;
    }
    *ret_has_value = value.has_value();
  });
}

AOTITorchError torch_incref_symint(int64_t word) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    auto value = c10::SymInt(c10::SymInt::UNCHECKED, word);
    if (value.is_heap_allocated()) {
      c10::raw::intrusive_ptr::incref(std::move(value).release());
    }
  });
}

AOTITorchError torch_decref_symint(int64_t word) {
  // The local SymInt adopts the word; its destructor releases the owned
  // reference. Update this shim if the native adoption or destruction behavior
  // changes.
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { auto value = c10::SymInt(c10::SymInt::UNCHECKED, word); });
}

AOTITorchError torch_stream_native_handle(
    StreamHandle stream,
    void** ret_native_handle) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    c10::Stream* stream_ptr = reinterpret_cast<c10::Stream*>(stream);
    *ret_native_handle = stream_ptr->native_handle();
  });
}

AOTITorchError torch_new_generator_handle(
    AtenGeneratorHandle self,
    AtenGeneratorHandle* ret_new_generator) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    at::Generator* generator =
        torch::aot_inductor::generator_handle_to_generator_pointer(self);
    *ret_new_generator =
        torch::aot_inductor::generator_pointer_to_generator_handle(
            new at::Generator(*generator));
  });
}

AOTITorchError torch_delete_generator(AtenGeneratorHandle generator) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    delete torch::aot_inductor::generator_handle_to_generator_pointer(
        generator);
  });
}

AOTITorchError torch_generator_get_device(
    AtenGeneratorHandle generator,
    int32_t* ret_device_type,
    int32_t* ret_device_index) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    c10::Device device =
        torch::aot_inductor::generator_handle_to_generator_pointer(generator)
            ->device();
    *ret_device_type = static_cast<int32_t>(device.type());
    *ret_device_index = static_cast<int16_t>(device.index());
  });
}

AOTI_TORCH_EXPORT const char* torch_exception_get_what() {
  return torch::csrc::shim::details ::get_torch_exception_what().c_str();
}

AOTI_TORCH_EXPORT const char* torch_exception_get_what_without_backtrace() {
  return torch::csrc::shim::details ::
      get_torch_exception_what_without_backtrace()
          .c_str();
}

AOTI_TORCH_EXPORT bool torch_is_warn_always_enabled() {
  return c10::WarningUtils::get_warnAlways();
}

AOTI_TORCH_EXPORT int32_t torch_transpose_type_no_transpose() {
  return static_cast<int32_t>(at::native::TransposeType::NoTranspose);
}

AOTI_TORCH_EXPORT int32_t torch_transpose_type_transpose() {
  return static_cast<int32_t>(at::native::TransposeType::Transpose);
}

AOTI_TORCH_EXPORT int32_t torch_transpose_type_conj_transpose() {
  return static_cast<int32_t>(at::native::TransposeType::ConjTranspose);
}

AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    int32_t dtype_a,
    int32_t dtype_b,
    int32_t dtype_c,
    bool add_C,
    const void* A,
    const void* B,
    void* C,
    bool is_vnni) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto a_type = static_cast<c10::ScalarType>(dtype_a);
    const auto b_type = static_cast<c10::ScalarType>(dtype_b);
    const auto c_type = static_cast<c10::ScalarType>(dtype_c);
    const auto call_brgemm = [&](auto* a_ptr, auto* b_ptr, auto* c_ptr) {
      at::native::cpublas::brgemm(
          M, N, K, ld_a, ld_b, ld_c, add_C, a_ptr, b_ptr, c_ptr, is_vnni);
    };

    if (a_type == c10::ScalarType::Half && b_type == c10::ScalarType::Half &&
        c_type == c10::ScalarType::Float) {
      call_brgemm(
          static_cast<const at::Half*>(A),
          static_cast<const at::Half*>(B),
          static_cast<float*>(C));
    } else if (
        a_type == c10::ScalarType::BFloat16 &&
        b_type == c10::ScalarType::BFloat16 &&
        c_type == c10::ScalarType::Float) {
      call_brgemm(
          static_cast<const at::BFloat16*>(A),
          static_cast<const at::BFloat16*>(B),
          static_cast<float*>(C));
    } else if (
        a_type == c10::ScalarType::Float && b_type == c10::ScalarType::Float &&
        c_type == c10::ScalarType::Float) {
      call_brgemm(
          static_cast<const float*>(A),
          static_cast<const float*>(B),
          static_cast<float*>(C));
    } else if (
        a_type == c10::ScalarType::Byte && b_type == c10::ScalarType::Byte &&
        c_type == c10::ScalarType::Int) {
      call_brgemm(
          static_cast<const unsigned char*>(A),
          static_cast<const unsigned char*>(B),
          static_cast<int32_t*>(C));
    } else if (
        a_type == c10::ScalarType::Byte && b_type == c10::ScalarType::Char &&
        c_type == c10::ScalarType::Int) {
      call_brgemm(
          static_cast<const unsigned char*>(A),
          static_cast<const signed char*>(B),
          static_cast<int32_t*>(C));
    } else if (
        a_type == c10::ScalarType::Char && b_type == c10::ScalarType::Char &&
        c_type == c10::ScalarType::Int) {
      call_brgemm(
          static_cast<const signed char*>(A),
          static_cast<const signed char*>(B),
          static_cast<int32_t*>(C));
    } else if (
        a_type == c10::ScalarType::Float8_e4m3fn &&
        b_type == c10::ScalarType::Float8_e4m3fn &&
        c_type == c10::ScalarType::Float) {
      call_brgemm(
          static_cast<const at::Float8_e4m3fn*>(A),
          static_cast<const at::Float8_e4m3fn*>(B),
          static_cast<float*>(C));
    } else if (
        a_type == c10::ScalarType::Float8_e5m2 &&
        b_type == c10::ScalarType::Float8_e5m2 &&
        c_type == c10::ScalarType::Float) {
      call_brgemm(
          static_cast<const at::Float8_e5m2*>(A),
          static_cast<const at::Float8_e5m2*>(B),
          static_cast<float*>(C));
    } else {
      TORCH_CHECK(
          false,
          "Unsupported cpublas::brgemm dtype combination: ",
          a_type,
          ", ",
          b_type,
          " -> ",
          c_type);
    }
  });
}

AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_brgemm_release(bool is_vnni) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE(
      { at::native::cpublas::brgemm_release(is_vnni); });
}

AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_gemm_no_downcast_float64(
    int32_t device_type,
    int32_t dtype,
    int32_t transa,
    int32_t transb,
    int64_t m,
    int64_t n,
    int64_t k,
    double alpha,
    const void* a,
    int64_t lda,
    const void* b,
    int64_t ldb,
    double beta,
    void* c,
    int64_t ldc) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const c10::Scalar alpha_scalar(alpha);
    const c10::Scalar beta_scalar(beta);
    at::native::cpublas::gemm_no_downcast_stub(
        static_cast<c10::DeviceType>(device_type),
        static_cast<c10::ScalarType>(dtype),
        static_cast<at::native::TransposeType>(transa),
        static_cast<at::native::TransposeType>(transb),
        m,
        n,
        k,
        alpha_scalar,
        a,
        lda,
        b,
        ldb,
        beta_scalar,
        c,
        ldc);
  });
}

AOTI_TORCH_EXPORT AOTITorchError
torch_cpublas_could_pack(int32_t dtype, bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    *ret = at::native::cpublas::could_pack(static_cast<c10::ScalarType>(dtype));
  });
}

struct TorchProcessGroupOpaque {
#ifdef USE_DISTRIBUTED
  std::shared_ptr<c10d::ProcessGroup> group;
#endif
};

struct TorchWorkOpaque {
#ifdef USE_DISTRIBUTED
  std::shared_ptr<c10d::ProcessGroup> group;
  std::vector<at::Tensor> tensors;
  c10::intrusive_ptr<c10d::Work> work;
#endif
};

#ifdef USE_DISTRIBUTED
namespace {

std::vector<at::Tensor> stable_collective_tensors(
    const AtenTensorHandle* tensors,
    size_t count) {
  TORCH_CHECK(
      tensors != nullptr && count > 0, "expected a nonempty tensor array");
  std::vector<at::Tensor> result;
  result.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    TORCH_CHECK(tensors[i] != nullptr, "tensor handle must not be null");
    result.push_back(
        *torch::aot_inductor::tensor_handle_to_tensor_pointer(tensors[i]));
  }
  return result;
}

c10d::ReduceOp stable_reduce_op(int32_t op) {
  switch (op) {
    case 0:
      return c10d::ReduceOp::SUM;
    case 1:
      return c10d::ReduceOp::AVG;
    case 2:
      return c10d::ReduceOp::PRODUCT;
    case 3:
      return c10d::ReduceOp::MIN;
    case 4:
      return c10d::ReduceOp::MAX;
    case 5:
      return c10d::ReduceOp::BAND;
    case 6:
      return c10d::ReduceOp::BOR;
    case 7:
      return c10d::ReduceOp::BXOR;
    default:
      TORCH_CHECK(false, "invalid stable reduction code: ", op);
  }
}

std::unique_ptr<TorchWorkOpaque> stable_collective_work(
    TorchProcessGroupHandle group,
    TorchWorkHandle* ret) {
  TORCH_CHECK(ret != nullptr, "ret must not be null");
  *ret = nullptr;
  TORCH_CHECK(group != nullptr, "group must not be null");
  auto result = std::make_unique<TorchWorkOpaque>();
  result->group = group->group;
  return result;
}

} // namespace
#endif

AOTITorchError torch_delete_process_group(TorchProcessGroupHandle group) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({ delete group; });
}

AOTITorchError torch_delete_work(TorchWorkHandle work) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({ delete work; });
}

AOTITorchError torch_process_group_from_pyobject(
    void* obj,
    TorchProcessGroupHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(ret != nullptr, "ret must not be null");
    *ret = nullptr;
    auto result = std::make_unique<TorchProcessGroupOpaque>();
    result->group =
        torch::detail::getPyObjectConversionImpl().process_group_from_pyobject(
            static_cast<PyObject*>(obj));
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_rank(
    TorchProcessGroupHandle group,
    int64_t* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(group && ret, "group and ret must not be null");
    *ret = group->group->getRank();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_size(
    TorchProcessGroupHandle group,
    int64_t* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(group && ret, "group and ret must not be null");
    *ret = group->group->getSize();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_backend(
    TorchProcessGroupHandle group,
    StringHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(group && ret, "group and ret must not be null");
    *ret = nullptr;
    auto name = std::make_unique<std::string>(group->group->getBackendName());
    *ret = reinterpret_cast<StringHandle>(name.release());
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_allreduce(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int32_t reduce_op,
    TorchWorkHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    auto result = stable_collective_work(group, ret);
    c10d::AllreduceOptions options;
    options.reduceOp = stable_reduce_op(reduce_op);
    result->tensors = stable_collective_tensors(tensors, count);
    result->work = result->group->allreduce(result->tensors, options);
    TORCH_CHECK(result->work, "backend returned no Work");
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_allreduce_coalesced(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int32_t reduce_op,
    TorchWorkHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    auto result = stable_collective_work(group, ret);
    c10d::AllreduceCoalescedOptions options;
    options.reduceOp = stable_reduce_op(reduce_op);
    result->tensors = stable_collective_tensors(tensors, count);
    result->work = result->group->allreduce_coalesced(result->tensors, options);
    TORCH_CHECK(result->work, "backend returned no Work");
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_broadcast(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int64_t root_rank,
    int64_t root_tensor,
    TorchWorkHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    auto result = stable_collective_work(group, ret);
    TORCH_CHECK(
        root_rank >= 0 && root_rank < result->group->getSize(),
        "invalid root rank");
    TORCH_CHECK(
        root_tensor >= 0 && static_cast<size_t>(root_tensor) < count,
        "invalid root tensor");
    result->tensors = stable_collective_tensors(tensors, count);
    c10d::BroadcastOptions options;
    options.rootRank = root_rank;
    options.rootTensor = root_tensor;
    result->work = result->group->broadcast(result->tensors, options);
    TORCH_CHECK(result->work, "backend returned no Work");
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_allgather(
    TorchProcessGroupHandle group,
    AtenTensorHandle input,
    const AtenTensorHandle* outputs,
    size_t count,
    TorchWorkHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    auto result = stable_collective_work(group, ret);
    TORCH_CHECK(
        count == static_cast<size_t>(result->group->getSize()),
        "allgather needs one output per rank");
    auto inputs = stable_collective_tensors(&input, 1);
    auto output_tensors = stable_collective_tensors(outputs, count);
    result->tensors = output_tensors;
    result->tensors.push_back(inputs[0]);
    std::vector<std::vector<at::Tensor>> nested_outputs{output_tensors};
    result->work = result->group->allgather(nested_outputs, inputs);
    TORCH_CHECK(result->work, "backend returned no Work");
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_process_group_barrier(
    TorchProcessGroupHandle group,
    const int64_t* device_ids,
    size_t count,
    TorchWorkHandle* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    auto result = stable_collective_work(group, ret);
    TORCH_CHECK(
        count == 0 || device_ids != nullptr,
        "device_ids must not be null when count is nonzero");
    c10d::BarrierOptions options;
    for (size_t i = 0; i < count; ++i) {
      TORCH_CHECK(device_ids[i] >= 0, "invalid barrier device index");
      options.device_ids.push_back(device_ids[i]);
    }
    result->work = result->group->barrier(options);
    TORCH_CHECK(result->work, "backend returned no Work");
    *ret = result.release();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_work_wait(
    TorchWorkHandle work,
    int64_t timeout_ms,
    bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(work && ret, "work and ret must not be null");
    TORCH_CHECK(timeout_ms >= 0, "timeout_ms must be nonnegative");
    *ret = work->work->wait(std::chrono::milliseconds(timeout_ms));
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}

AOTITorchError torch_work_is_completed(TorchWorkHandle work, bool* ret) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
#ifdef USE_DISTRIBUTED
    TORCH_CHECK(work && ret, "work and ret must not be null");
    *ret = work->work->isCompleted();
#else
    TORCH_CHECK(false, "stable c10d requires a PyTorch build with USE_DISTRIBUTED=1");
#endif
  });
}
