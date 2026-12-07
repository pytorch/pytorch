#pragma once

#include <torch/csrc/stable/stableivalue_conversions.h>
#include <variant>

HIDDEN_NAMESPACE_BEGIN(torch, stable, detail)
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

// Numeric/symbolic family extension point. Double/bool and non-family types
// retain their normal codec until a real symbolic type/codec is provided.
template <typename T>
struct ScalarFamily { using numeric_type = T; using symbolic_type = void; };
template <> struct ScalarFamily<int64_t> {
  using numeric_type = int64_t;
  using symbolic_type = SymInt;
  static SymInt promote(int64_t value) { return SymInt(value); }
  static int64_t materialize(SymInt value) { return value.toInt(); }
};
template <> struct ScalarFamily<SymInt> : ScalarFamily<int64_t> {};

template <typename To, typename From>
struct ScalarProject {
  static To call(From value) {
    using Target = std::remove_cv_t<To>;
    using Source = std::remove_cv_t<From>;
    using Family = ScalarFamily<Target>;
    if constexpr (std::is_same_v<Target, Source>) { return value; }
    else if constexpr (std::is_same_v<Target, typename Family::symbolic_type>) {
      static_assert(std::is_same_v<Source, typename Family::numeric_type>);
      return Family::promote(std::move(value));
    } else {
      static_assert(std::is_same_v<Target, typename Family::numeric_type> &&
                    std::is_same_v<Source, typename Family::symbolic_type>);
      return Family::materialize(std::move(value));
    }
  }
};
template <typename To, typename From>
struct ScalarProject<std::optional<To>, std::optional<From>> {
  static std::optional<To> call(std::optional<From> value) {
    if constexpr (std::is_same_v<To, From>) { return value; }
    if (!value) { return std::nullopt; }
    return ScalarProject<To, From>::call(std::move(*value));
  }
};
template <typename To, typename From>
struct ScalarProject<std::vector<To>, std::vector<From>> {
  static std::vector<To> call(std::vector<From> value) {
    if constexpr (std::is_same_v<To, From>) { return value; }
    std::vector<To> result;
    result.reserve(value.size());
    for (auto&& item : value) { result.push_back(ScalarProject<To, From>::call(std::move(item))); }
    return result;
  }
};

template <typename To, typename From>
struct ScalarProject<std::vector<To>, torch::headeronly::HeaderOnlyArrayRef<From>> {
  static std::vector<To> call(torch::headeronly::HeaderOnlyArrayRef<From> value) {
    using Element = std::remove_cv_t<From>;
    if (value.empty()) { return {}; }
    return ScalarProject<std::vector<To>, std::vector<Element>>::call(
        std::vector<Element>(value.begin(), value.end()));
  }
};

template <template <class...> class C, typename T> struct WrappedSymbolic { using type = C<T>; };
template <template <class...> class C> struct WrappedSymbolic<C, void> { using type = void; };
template <typename T> struct ScalarTypes : ScalarFamily<std::remove_cv_t<T>> {};
// Keep views for identity codecs. Projection to a different leaf type needs
// explicit owning storage, never vector construction from a view object.
template <typename T> struct ScalarTypes<torch::headeronly::HeaderOnlyArrayRef<T>> {
  using View = torch::headeronly::HeaderOnlyArrayRef<T>;
  using Element = std::remove_cv_t<T>;
  using N = typename ScalarTypes<Element>::numeric_type;
  using S = typename ScalarTypes<Element>::symbolic_type;
  using numeric_type = std::conditional_t<std::is_same_v<Element, N>, View, std::vector<N>>;
  using symbolic_type = std::conditional_t<std::is_same_v<Element, S>, View,
      typename WrappedSymbolic<std::vector, S>::type>;
};
template <typename T> struct ScalarTypes<std::optional<T>> {
  using numeric_type = std::optional<typename ScalarTypes<T>::numeric_type>;
  using symbolic_type = typename WrappedSymbolic<std::optional, typename ScalarTypes<T>::symbolic_type>::type;
};
template <typename T> struct ScalarTypes<std::vector<T>> {
  using numeric_type = std::vector<typename ScalarTypes<T>::numeric_type>;
  using symbolic_type = typename WrappedSymbolic<std::vector, typename ScalarTypes<T>::symbolic_type>::type;
};
template <typename N, typename S> struct ScalarOwner { using type = std::variant<N, S>; };
template <typename N> struct ScalarOwner<N, void> { using type = N; };

template <typename T> struct ContainsBoolVector : std::false_type {};
template <> struct ContainsBoolVector<std::vector<bool>> : std::true_type {};
template <typename T> struct ContainsBoolVector<std::vector<T>> : ContainsBoolVector<T> {};
template <typename T> struct ContainsBoolVector<std::optional<T>> : ContainsBoolVector<T> {};
template <typename T> StableIValue box_scalar_value(T value) {
  if constexpr (ContainsBoolVector<T>::value) {
    static_assert(!ContainsBoolVector<T>::value, "Nested vector<bool> return storage is unsupported");
  } else { return from(std::move(value)); }
}
// Use the existing bool ArrayRef codec, not vector<bool>'s bitfield storage.
inline StableIValue box_scalar_value(std::vector<bool> value) {
  auto contiguous = std::make_unique<bool[]>(value.size());
  for (size_t i = 0; i < value.size(); ++i) { contiguous[i] = value[i]; }
  return from(torch::headeronly::HeaderOnlyArrayRef<bool>(contiguous.get(), value.size()));
}

// Owner staging is separate from projection so guards never strand later input
// owners or an already boxed output. Only two-form families need a variant.
template <typename T>
struct ScalarCodec {
  using Numeric = typename ScalarTypes<T>::numeric_type;
  using Symbolic = typename ScalarTypes<T>::symbolic_type;
  using Owner = typename ScalarOwner<Numeric, Symbolic>::type;
  static constexpr bool symbolic_available = !std::is_void_v<Symbolic>;
  static void validate(uint8_t mode) {
    STD_TORCH_CHECK(mode <= 1 && (!mode || symbolic_available), "Unsupported symbolic scalar wire mode");
  }
  static Owner decode(StableIValue value, uint8_t mode) {
    if constexpr (symbolic_available) {
      if (mode) { return Owner{std::in_place_index<1>, to<Symbolic>(value)}; }
      return Owner{std::in_place_index<0>, to<Numeric>(value)};
    } else { return to<Numeric>(value); }
  }
  static T project(Owner value) {
    if constexpr (symbolic_available) {
      return std::visit([](auto item) { return ScalarProject<T, decltype(item)>::call(std::move(item)); }, std::move(value));
    } else { return ScalarProject<T, Numeric>::call(std::move(value)); }
  }
  static Owner output(T value, uint8_t mode) {
    if constexpr (symbolic_available) {
      if (mode) { return Owner{std::in_place_index<1>, ScalarProject<Symbolic, T>::call(std::move(value))}; }
      return Owner{std::in_place_index<0>, ScalarProject<Numeric, T>::call(std::move(value))};
    } else { return ScalarProject<Numeric, T>::call(std::move(value)); }
  }
  static StableIValue encode(Owner value) {
    if constexpr (symbolic_available) {
      return std::visit([](auto item) { return box_scalar_value(std::move(item)); }, std::move(value));
    } else { return box_scalar_value(std::move(value)); }
  }
};

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
HIDDEN_NAMESPACE_END(torch, stable, detail)
