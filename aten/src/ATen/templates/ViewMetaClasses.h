#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
// ${generated_comment}

#include <ATen/FunctionalStorageImpl.h>
#include <typeinfo>

namespace at {
namespace functionalization {

${view_meta_declarations}

// These views map a contiguous input to a contiguous subrange in storage
// order, even when functionalization materializes the view as a copy.
inline bool preserves_contiguous_range([[maybe_unused]] const ViewMeta& meta) {
#if ${has_view_meta_classes}
  if (typeid(meta) == typeid(slice_Tensor_ViewMeta)) {
    const auto& slice = static_cast<const slice_Tensor_ViewMeta&>(meta);
    return slice.dim == 0 && slice.step.maybe_as_int() == 1;
  }
  return typeid(meta) == typeid(view_ViewMeta);
#else
  return false;
#endif
}

} // namespace functionalization
} // namespace at
