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
#include <array>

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
  //   fn: a boxed function with schema
  //       (StableIValue* stack, uint64_t num_inputs, uint64_t num_outputs) ->
  //       void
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
  // Select the C registration API by the minimum runtime target. For >=2.16,
  // TORCH_BOX supplies the descriptor; the convention above applies to fn.fn.
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  StableLibrary& impl(const char* name, const TorchBoxedKernelDescriptor& fn) {
    STABLE_TORCH_ERROR_CODE_CHECK(torch_library_impl_v2(
        lib_, name, &fn, TORCH_ABI_VERSION, TORCH_FEATURE_VERSION));
#else
  StableLibrary& impl(
      const char* name,
      void (*fn)(StableIValue*, uint64_t, uint64_t)) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_library_impl(lib_, name, fn, TORCH_ABI_VERSION));
#else
    STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_library_impl(lib_, name, fn));
#endif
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
std::tuple<T...> unbox_to_tuple_impl(
    StableIValue* stack,
    std::index_sequence<I...> /*unused*/) {
  return std::make_tuple(to<T>(stack[I])...);
}

template <class... T>
std::tuple<T...> unbox_to_tuple(StableIValue* stack) {
  return unbox_to_tuple_impl<T...>(
      stack, std::make_index_sequence<sizeof...(T)>());
}

template <class... T, std::size_t... I>
void box_from_tuple_impl(
    StableIValue* stack,
    std::tuple<T...> vals,
    std::index_sequence<I...> /*unused*/) {
  ((stack[I] = from<T>(std::get<I>(vals))), ...);
}

template <class... T>
void box_from_tuple(StableIValue* stack, std::tuple<T...> vals) {
  box_from_tuple_impl<T...>(
      stack, std::move(vals), std::make_index_sequence<sizeof...(T)>());
}

template <typename T>
struct ReturnTuple { using type = std::tuple<std::decay_t<T>>; };
template <typename... T>
struct ReturnTuple<std::tuple<T...>> { using type = std::tuple<std::decay_t<T>...>; };
template <>
struct ReturnTuple<void> { using type = std::tuple<>; };
template <typename T>
using return_tuple_t = typename ReturnTuple<std::remove_cv_t<std::remove_reference_t<T>>>::type;

template <typename ReturnType, typename Parameters, typename FuncT, FuncT* func>
struct boxer_impl;

template <typename ReturnType, typename... ParameterTypes, typename FuncT, FuncT* func>
struct boxer_impl<ReturnType, torch::headeronly::guts::typelist::typelist<ParameterTypes...>, FuncT, func> {
  static void boxed_fn(StableIValue* stack, uint64_t num_args, uint64_t num_outputs) {
    using Returns = return_tuple_t<ReturnType>;
    STD_TORCH_CHECK(num_args == sizeof...(ParameterTypes),
                    "Registered schema has ", num_args, " args, but the kernel to box has ", sizeof...(ParameterTypes));
    STD_TORCH_CHECK(num_outputs == std::tuple_size_v<Returns>,
                    "Registered schema has ", num_outputs, " outputs, but the kernel to box has ", std::tuple_size_v<Returns>);
    auto args = unbox_to_tuple<unbox_type_t<ParameterTypes>...>(stack);
    if constexpr (std::tuple_size_v<Returns> == 0) {
      std::apply(func, args);
    } else {
      Returns results{std::apply(func, args)};
      box_from_tuple(stack, std::move(results));
    }
  }
};

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
// Future symbolic classes specialize this trait when their codec is available.
template <typename T>
struct ScalarFamily { using symbolic_type = void; };
template <>
struct ScalarFamily<torch::stable::SymInt> { using symbolic_type = torch::stable::SymInt; };
template <typename T>
struct ScalarMode : std::integral_constant<uint8_t,
    !std::is_void_v<typename ScalarFamily<T>::symbolic_type> &&
            std::is_same_v<T, typename ScalarFamily<T>::symbolic_type>
        ? TORCH_BOXED_SYMBOLIC : TORCH_BOXED_CONCRETE> {};
template <typename T>
struct ScalarMode<std::optional<T>> : ScalarMode<std::remove_cv_t<T>> {};
template <typename T>
struct ScalarMode<std::vector<T>> : ScalarMode<std::remove_cv_t<T>> {};
template <typename T>
struct ScalarMode<torch::headeronly::HeaderOnlyArrayRef<T>> : ScalarMode<std::remove_cv_t<T>> {};
template <typename T>
inline constexpr uint8_t scalar_mode_v = ScalarMode<std::remove_cv_t<std::remove_reference_t<T>>>::value;
template <typename T>
struct ScalarModes;
template <typename... T>
struct ScalarModes<std::tuple<T...>> {
  inline static constexpr std::array<uint8_t, sizeof...(T)> values{scalar_mode_v<T>...};
};
#endif

template <typename FuncT, FuncT* func>
struct boxer {
  using FunctionTraits =
      torch::headeronly::guts::infer_function_traits_t<FuncT>;

  static void boxed_fn(
      StableIValue* stack,
      uint64_t num_args,
      uint64_t num_outputs) {
    boxer_impl<
        typename FunctionTraits::return_type,
        typename FunctionTraits::parameter_types,
        FuncT,
        func>::boxed_fn(stack, num_args, num_outputs);
  }
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  using Parameters = torch::headeronly::guts::typelist::to_tuple_t<typename FunctionTraits::parameter_types>;
  inline static constexpr auto inputs = ScalarModes<Parameters>::values;
  inline static constexpr auto outputs = ScalarModes<return_tuple_t<typename FunctionTraits::return_type>>::values;
  inline static constexpr auto modes = [] {
    std::array<uint8_t, inputs.size() + outputs.size()> result{};
    for (size_t i = 0; i < inputs.size(); ++i) result[i] = inputs[i];
    for (size_t i = 0; i < outputs.size(); ++i) result[inputs.size() + i] = outputs[i];
    return result;
  }();
  inline static constexpr TorchBoxedKernelDescriptor descriptor{
      &boxed_fn, inputs.size(), outputs.size(), modes.data()};
#endif
};

HIDDEN_NAMESPACE_END(torch, stable, detail)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#define TORCH_BOX(func)                                               \
  torch::stable::detail::boxer<                                       \
      std::remove_pointer_t<std::remove_reference_t<decltype(func)>>, \
      (func)>::descriptor
#else
#define TORCH_BOX(func)                                               \
  torch::stable::detail::boxer<                                       \
      std::remove_pointer_t<std::remove_reference_t<decltype(func)>>, \
      (func)>::boxed_fn
#endif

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
