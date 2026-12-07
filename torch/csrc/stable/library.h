#pragma once
// this file can only have stable stuff! Akin to shim.h
// but unlike shim.h, this file can contain header-only C++
// code for better UX.

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/c/shim.h>
#include <torch/headeronly/core/enum_tag.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/Metaprogramming.h>

// Technically, this file doesn't use anything from stableivalue_conversions.h,
// but we need to include it here as the contents of stableivalue_conversions.h
// used to live here and so we need to expose them for backwards compatibility.
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/csrc/stable/version.h>
#include <torch/csrc/stable/scalar_codec.h>

HIDDEN_NAMESPACE_BEGIN(torch, stable, detail)

class StableLibrary final {
 private:
  TorchLibraryHandle lib_;

 public:
  enum class Kind {
    DEF,
    IMPL,
    FRAGMENT,
  };

  // constructor
  /// \private
  ///
  /// Use STABLE_TORCH_LIBRARY or STABLE_TORCH_LIBRARY_IMPL() instead of using
  /// these constructors directly
  StableLibrary(
      Kind kind,
      const char* ns,
      const char* k,
      const char* file,
      uint32_t line) {
    if (kind == Kind::IMPL) {
      aoti_torch_library_init_impl(ns, k, file, line, &lib_);
    } else if (kind == Kind::DEF) {
      aoti_torch_library_init_def(ns, file, line, &lib_);
    } else { // kind == FRAGMENT
      aoti_torch_library_init_fragment(ns, file, line, &lib_);
    }
  }

  // do not permit copy
  StableLibrary(const StableLibrary&) = delete;
  StableLibrary& operator=(const StableLibrary&) = delete;

  // do not permit move
  StableLibrary(StableLibrary&& other) = delete;
  StableLibrary& operator=(StableLibrary&& other) = delete;

  ~StableLibrary() {
    aoti_torch_delete_library_object(lib_);
  }

  // corresponds to a limited, stable version of torch::library::impl()
  // Inputs:
  //   name: the name of the function to implement
  //   fn: boxed callback receiving stack and input/output counts. Targets
  //       >= 2.16 additionally receive borrowed per-slot symbolic wire modes.
  // fn should follow the calling convention of our boxed kernels that convert
  // to IValues. fn will be called with a StableIValue* array of length
  // max(num_inputs, num_outputs), where the first num_inputs entries are
  // populated with inputs. fn is responsible for stealing the memory of the
  // inputs, in effect "popping" them off the stack, and then populating the
  // stack with StableIValue outputs. Concretely, fn should:
  //    1. read StableIValue inputs from the given stack
  //    2. convert the inputs to the proper types
  //    3. call the function corresponding to name with the inputs
  //    4. convert the outputs to StableIValues
  //    5. populate the now empty stack with StableIValue outputs
  // If the operation corresponding to name takes in 4 inputs and returns 2
  // outputs, fn should expect stack to contain 4 StableIValues:
  //    [stable_arg1, stable_arg2, stable_arg3, stable_arg4]
  // to end, fn should fill the stack with 2 StableIValues representing outputs:
  //    [stable_ret1, stable_ret2, -, -]
  // Select the C registration API by the minimum runtime target.
  StableLibrary& impl(
      const char* name,
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
      void (*fn)(StableIValue*, uint64_t, uint64_t, const uint8_t*)) {
#else
      void (*fn)(StableIValue*, uint64_t, uint64_t)) {
#endif
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
    STABLE_TORCH_ERROR_CODE_CHECK(torch_library_impl_v2(
        lib_, name, fn, TORCH_ABI_VERSION, TORCH_FEATURE_VERSION));
#elif TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_library_impl(lib_, name, fn, TORCH_ABI_VERSION));
#else
    STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_library_impl(lib_, name, fn));
#endif
    return *this;
  }

  // corresponds to a limited, stable version of torch::library::def()
  StableLibrary& def(const char* schema) {
    STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_library_def(lib_, schema));
    return *this;
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_12_0
  // corresponds to a limited, stable version of torch::library::def() with tags
  StableLibrary& def(const char* schema, const std::vector<at::Tag>& tags) {
    std::vector<int32_t> tag_ints;
    tag_ints.reserve(tags.size());
    for (auto t : tags) {
      tag_ints.push_back(
          torch::stable::detail::to<int32_t>(torch::stable::detail::from(t)));
    }
    STABLE_TORCH_ERROR_CODE_CHECK(torch_library_def_with_tags(
        lib_, schema, tag_ints.data(), static_cast<int32_t>(tag_ints.size())));
    return *this;
  }
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_12_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0
  // corresponds to a limited, stable version of
  // torch::library::set_python_module()
  StableLibrary& set_python_module(
      const char* pymodule,
      const char* context = "") {
    torch_library_set_python_module(lib_, pymodule, context);
    return *this;
  }
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0
};

class StableTorchLibraryInit final {
 private:
  using InitFn = void(StableLibrary&);
  StableLibrary lib_;

 public:
  StableTorchLibraryInit(
      StableLibrary::Kind kind,
      InitFn* fn,
      const char* ns,
      const char* k,
      const char* file,
      uint32_t line)
      : lib_(kind, ns, k, file, line) {
    fn(lib_);
  }
};

// type mapper: since to<HeaderOnlyArrayRef<T>> cannot exist,
// we map that to to<std::vector<T>> to preserve ownership semantics.
// note that unbox_type_t is used to convert ParamTypes, so that
// the tuple holding the arguments will have proper ownership too.
template <typename T>
struct UnboxType {
  using type = T;
};

template <typename T>
struct UnboxType<torch::headeronly::HeaderOnlyArrayRef<T>> {
  using type = std::vector<T>;
};

template <typename T>
struct UnboxType<std::optional<torch::headeronly::HeaderOnlyArrayRef<T>>> {
  using type = std::optional<std::vector<T>>;
};

template <>
struct UnboxType<std::string_view> {
  using type = std::string;
};

// const and reference are stripped before UnboxType is applied
// in order to avoid ambiguous template matches
template <typename T>
using unbox_type_t =
    typename UnboxType<std::remove_cv_t<std::remove_reference_t<T>>>::type;

template <class... T, std::size_t... I>
void validate_box_modes_impl([[maybe_unused]] const uint8_t* modes, std::index_sequence<I...>) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  STD_TORCH_CHECK(sizeof...(T) == 0 || modes, "Null symbolic wire modes");
  (ScalarCodec<std::decay_t<T>>::validate(modes[I]), ...);
#endif
}
template <class... T>
void validate_box_modes(const uint8_t* modes) {
  validate_box_modes_impl<T...>(modes, std::make_index_sequence<sizeof...(T)>());
}

template <class... T, std::size_t... I>
std::tuple<T...> unbox_to_tuple_impl(
    StableIValue* stack, [[maybe_unused]] const uint8_t* modes,
    std::index_sequence<I...> /*unused*/) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  validate_box_modes<T...>(modes);
  // Adopt ALL canonical input owners before any projection can guard/throw.
  std::tuple<typename ScalarCodec<T>::Owner...> owners{ScalarCodec<T>::decode(stack[I], modes[I])...};
  return std::tuple<T...>{ScalarCodec<T>::project(std::move(std::get<I>(owners)))...};
#else
  return std::make_tuple(to<T>(stack[I])...);
#endif
}

template <class... T>
std::tuple<T...> unbox_to_tuple(StableIValue* stack, const uint8_t* modes = nullptr) {
  return unbox_to_tuple_impl<T...>(stack, modes, std::make_index_sequence<sizeof...(T)>());
}

template <class... T, std::size_t... I>
void box_from_tuple_impl(
    StableIValue* stack, std::tuple<T...> vals,
    [[maybe_unused]] const uint8_t* modes,
    std::index_sequence<I...> /*unused*/) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  validate_box_modes<T...>(modes);
  // Project ALL returns before boxing ANY owner, including numeric guards.
  // Keep declared backing storage alive while every owner is projected/boxed;
  // a later returned view may alias an earlier vector in vals.
  std::tuple<typename ScalarCodec<std::decay_t<T>>::Owner...> owners{
      ScalarCodec<std::decay_t<T>>::output(std::get<I>(vals), modes[I])...};
  ((stack[I] = ScalarCodec<std::decay_t<T>>::encode(std::move(std::get<I>(owners)))), ...);
#else
  ((stack[I] = from<T>(std::get<I>(vals))), ...);
#endif
}

template <class... T>
void box_from_tuple(StableIValue* stack, std::tuple<T...> vals, const uint8_t* modes = nullptr) {
  box_from_tuple_impl<T...>(stack, std::move(vals), modes, std::make_index_sequence<sizeof...(T)>());
}

template <typename R>
struct BoxedReturn {
  using type = std::tuple<std::decay_t<R>>;
  static type wrap(R value) { return type{std::forward<R>(value)}; }
  static void validate(const uint8_t* modes) { validate_box_modes<std::decay_t<R>>(modes); }
};
template <typename... R>
struct BoxedReturn<std::tuple<R...>> {
  using type = std::tuple<std::decay_t<R>...>;
  static type wrap(std::tuple<R...> value) { return type(std::move(value)); }
  static void validate(const uint8_t* modes) { validate_box_modes<std::decay_t<R>...>(modes); }
};
template <> struct BoxedReturn<void> {
  using type = std::tuple<>;
  static void validate(const uint8_t*) {}
};

template <typename ReturnType, typename ParameterTypeList, typename FuncT, FuncT* func>
struct boxer_impl {
  static_assert(torch::headeronly::guts::false_t<ReturnType>::value, "Unsupported function schema for TORCH_BOX.");
};
template <typename ReturnType, typename... ParameterTypes, typename FuncT, FuncT* func>
struct boxer_impl<ReturnType, torch::headeronly::guts::typelist::typelist<ParameterTypes...>, FuncT, func> {
  static void boxed_fn(StableIValue* stack, uint64_t num_args, uint64_t num_outputs,
                       const uint8_t* symbolic_wire) {
    using Return = BoxedReturn<ReturnType>;
    STD_TORCH_CHECK(num_args == sizeof...(ParameterTypes), "Registered schema/kernel input count mismatch");
    STD_TORCH_CHECK(num_outputs == std::tuple_size_v<typename Return::type>, "Registered schema/kernel output count mismatch");
    const auto* output_modes = symbolic_wire ? symbolic_wire + num_args : nullptr;
    Return::validate(output_modes);
    auto args = unbox_to_tuple<unbox_type_t<ParameterTypes>...>(stack, symbolic_wire);
    if constexpr (std::is_void_v<ReturnType>) { std::apply(func, args); }
    else {
      auto result = Return::wrap(std::apply(func, args));
      box_from_tuple(stack, std::move(result), output_modes);
    }
  }
};

template <typename FuncT, FuncT* func>
struct boxer {
  using FunctionTraits =
      torch::headeronly::guts::infer_function_traits_t<FuncT>;

  static void boxed_fn(
      StableIValue* stack,
      uint64_t num_args,
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
      uint64_t num_outputs,
      const uint8_t* symbolic_wire) {
#else
      uint64_t num_outputs) {
    const uint8_t* symbolic_wire = nullptr;
#endif
    boxer_impl<
        typename FunctionTraits::return_type,
        typename FunctionTraits::parameter_types,
        FuncT,
        func>::boxed_fn(stack, num_args, num_outputs, symbolic_wire);
  }
};

HIDDEN_NAMESPACE_END(torch, stable, detail)

#define TORCH_BOX(func)                                               \
  torch::stable::detail::boxer<                                       \
      std::remove_pointer_t<std::remove_reference_t<decltype(func)>>, \
      (func)>::boxed_fn

#define STABLE_TORCH_LIBRARY_IMPL(ns, k, m) \
  _STABLE_TORCH_LIBRARY_IMPL(ns, k, m, C10_UID)

#define _STABLE_TORCH_LIBRARY_IMPL(ns, k, m, uid)                             \
  static void C10_CONCATENATE(                                                \
      STABLE_TORCH_LIBRARY_IMPL_init_##ns##_##k##_,                           \
      uid)(torch::stable::detail::StableLibrary&);                            \
  static const torch::stable::detail::StableTorchLibraryInit C10_CONCATENATE( \
      STABLE_TORCH_LIBRARY_IMPL_static_init_##ns##_##k##_, uid)(              \
      torch::stable::detail::StableLibrary::Kind::IMPL,                       \
      &C10_CONCATENATE(STABLE_TORCH_LIBRARY_IMPL_init_##ns##_##k##_, uid),    \
      C10_STRINGIZE(ns),                                                      \
      C10_STRINGIZE(k),                                                       \
      __FILE__,                                                               \
      __LINE__);                                                              \
  void C10_CONCATENATE(STABLE_TORCH_LIBRARY_IMPL_init_##ns##_##k##_, uid)(    \
      torch::stable::detail::StableLibrary & m)

#define STABLE_TORCH_LIBRARY(ns, m)                          \
  static void STABLE_TORCH_LIBRARY_init_##ns(                \
      torch::stable::detail::StableLibrary&);                \
  static const torch::stable::detail::StableTorchLibraryInit \
      STABLE_TORCH_LIBRARY_static_init_##ns(                 \
          torch::stable::detail::StableLibrary::Kind::DEF,   \
          &STABLE_TORCH_LIBRARY_init_##ns,                   \
          C10_STRINGIZE(ns),                                 \
          nullptr,                                           \
          __FILE__,                                          \
          __LINE__);                                         \
  void STABLE_TORCH_LIBRARY_init_##ns(torch::stable::detail::StableLibrary& m)

#define STABLE_TORCH_LIBRARY_FRAGMENT(ns, m) \
  _STABLE_TORCH_LIBRARY_FRAGMENT(ns, m, C10_UID)

#define _STABLE_TORCH_LIBRARY_FRAGMENT(ns, m, uid)                            \
  static void C10_CONCATENATE(                                                \
      STABLE_TORCH_LIBRARY_FRAGMENT_init_##ns##_,                             \
      uid)(torch::stable::detail::StableLibrary&);                            \
  static const torch::stable::detail::StableTorchLibraryInit C10_CONCATENATE( \
      STABLE_TORCH_LIBRARY_FRAGMENT_static_init_##ns##_, uid)(                \
      torch::stable::detail::StableLibrary::Kind::FRAGMENT,                   \
      &C10_CONCATENATE(STABLE_TORCH_LIBRARY_FRAGMENT_init_##ns##_, uid),      \
      C10_STRINGIZE(ns),                                                      \
      nullptr,                                                                \
      __FILE__,                                                               \
      __LINE__);                                                              \
  void C10_CONCATENATE(STABLE_TORCH_LIBRARY_FRAGMENT_init_##ns##_, uid)(      \
      torch::stable::detail::StableLibrary & m)
