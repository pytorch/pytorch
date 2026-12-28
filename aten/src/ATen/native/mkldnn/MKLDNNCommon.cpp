#include <ATen/native/mkldnn/MKLDNNCommon.h>
#include <ATen/OpaqueTensorImpl.h>
#include <c10/core/Allocator.h>
#include <torch/library.h>

#if AT_MKLDNN_ENABLED()

#include <ATen/native/mkldnn/Utils.h>
#include <ATen/native/mkldnn/detail/InnerProduct.h>
#include <dnnl.hpp>

namespace at::native {

/**
 * `IntrusivePtrTargetWrapper` wraps a custom storage handle  of a tensor
*  (as template param) and inherits `c10::intrusive_ptr_target` so that it
*  can be used with `c10::intrusive_ptr`.
 *
 * It currently only supports wrapping the custom handle by:
 * - Constructing with an existing custom handle by copy/move constructor.
 *
 * See `OpaqueTensorImpl::opaque_handle_`.
 *
 * NOTE: if this is generally useful we may want to move this to its own header.
 */
template <typename T>
struct TORCH_API IntrusivePtrTargetWrapper : c10::intrusive_ptr_target {
private:
  T target_;

public:
  IntrusivePtrTargetWrapper() = delete;
  IntrusivePtrTargetWrapper(const T& target): target_(target) {}
  IntrusivePtrTargetWrapper(T&& target): target_(std::move(target)) {}

  T& get_target() {
    return target_;
  }
};

using IDeepTensorWrapper = IntrusivePtrTargetWrapper<mkldnn::MkldnnMemory>;
using IDeepTensorWrapperPtr = c10::intrusive_ptr<IDeepTensorWrapper>;
using MKLDNNTensorImpl = OpaqueTensorImpl<IDeepTensorWrapperPtr>;
using MKLDNNTensor = Tensor;

dnnl::memory::data_type get_mkldnn_dtype(ScalarType type) {
  switch (type) {
    case ScalarType::Float:
      return dnnl::memory::data_type::f32;
    case ScalarType::QInt32:
      return dnnl::memory::data_type::s32;
    case ScalarType::QInt8:
    case ScalarType::Char:
      return dnnl::memory::data_type::s8;
    case ScalarType::QUInt8:
    case ScalarType::Byte:
      return dnnl::memory::data_type::u8;
    case ScalarType::BFloat16:
      return dnnl::memory::data_type::bf16;
    case ScalarType::Half:
      return dnnl::memory::data_type::f16;
    case ScalarType::Float8_e4m3fn:
      return dnnl::memory::data_type::f8_e4m3;
    case ScalarType::Float8_e5m2:
      return dnnl::memory::data_type::f8_e5m2;
    default:
      TORCH_CHECK(false, "get_mkldnn_dtype: unsupported data type");
  }
}

int64_t data_ptr_from_mkldnn(const Tensor& mkldnn_tensor) {
  MKLDNNTensorImpl *mklimpl = static_cast<MKLDNNTensorImpl *>(mkldnn_tensor.unsafeGetTensorImpl());
  void* data_ptr = mklimpl->unsafe_opaque_handle()->get_target().get_data_handle();
  return reinterpret_cast<int64_t>(data_ptr);
}

at::Tensor mkldnn_tensor_from_data_ptr(
    void* data_ptr,
    at::IntArrayRef dims,
    at::ScalarType dtype,
    at::Device device,
    const uint8_t* opaque_metadata,
    int64_t opaque_metadata_size) {
  std::vector<uint8_t> vector_serialized_md{
      opaque_metadata, opaque_metadata + opaque_metadata_size};
  mkldnn::MkldnnMemory::desc deserialized_ideep_desc;
#if DNNL_PREREQ(3, 4, 1)
  // groups is needed for grouped conv
  deserialized_ideep_desc = mkldnn::MkldnnMemory::desc(vector_serialized_md);
#else
  TORCH_CHECK(false, "Unexpected oneDNN version to do weight deserialization.");
#endif

  auto a = mkldnn::MkldnnMemory(deserialized_ideep_desc, data_ptr);
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  // The only packed 2-D fp16 tensor is a linear weight. Its layout follows the fp16 accumulation
  // setting of the process that packed it, which need not be this one's.
  if (dtype == at::kHalf && dims.size() == 2) {
    mkldnn::Attr attr;
    set_onednn_fp16_accumulation(attr, dtype);
    a = mkldnn::inner_product_forward_repack_weights(a, attr);
  }
#endif
  return at::native::new_with_mkldnn_memory(std::move(a), dtype, device);
}

Tensor new_with_mkldnn_memory(mkldnn::MkldnnMemory&& it, std::optional<ScalarType> dtype, std::optional<Device> device) {
  // NOTE: int32_t dims from MkldnnMemory but sizes needs int64_t
  // TODO: support int64_t dims in MkldnnMemory to avoid extra conversion
  auto dims = it.get_dims();
  IDeepTensorWrapperPtr handle = c10::make_intrusive<IDeepTensorWrapper>(std::move(it));
  caffe2::TypeMeta dtype_ = scalarTypeToTypeMeta(dtype_or_default(dtype));
  Device device_ = device_or_default(device);
  return detail::make_tensor<MKLDNNTensorImpl>(
    DispatchKeySet(DispatchKey::MkldnnCPU),
    dtype_, device_, handle,
    std::vector<int64_t>(dims.begin(), dims.end()));
}

mkldnn::MkldnnMemory& memory_from_mkldnn(const MKLDNNTensor& mkldnn_tensor) {
  TORCH_CHECK(mkldnn_tensor.is_mkldnn(),
             "memory_from_mkldnn expects MKL-DNN tensor input");
  MKLDNNTensorImpl *mklimpl = static_cast<MKLDNNTensorImpl *>(mkldnn_tensor.unsafeGetTensorImpl());
  return mklimpl->unsafe_opaque_handle()->get_target();
}

int64_t nbytes_from_mkldnn(const Tensor& mkldnn_tensor) {
  mkldnn::MkldnnMemory t = memory_from_mkldnn(mkldnn_tensor);
  return t.get_desc().get_size();
}

namespace {

enum class DenseViewAccess {
  Mutable,
  Const,
};

template <typename T>
T* dense_view_data_ptr(const Tensor& tensor, DenseViewAccess access) {
  return access == DenseViewAccess::Const
      ? const_cast<T*>(tensor.template const_data_ptr<T>())
      : tensor.template mutable_data_ptr<T>();
}

template <typename T>
mkldnn::MkldnnMemory typed_mkldnn_memory_view_from_dense(
    const Tensor& tensor,
    dnnl::memory::data_type data_type,
    DenseViewAccess access) {
  return {{tensor.sizes().vec(), data_type, tensor.strides().vec()},
          dense_view_data_ptr<T>(tensor, access)};
}

template <typename T>
mkldnn::MkldnnMemory typed_mkldnn_memory_view_from_dense(
    const Tensor& tensor,
    const mkldnn::MkldnnMemory::desc& desc,
    DenseViewAccess access) {
  return {desc, dense_view_data_ptr<T>(tensor, access)};
}

mkldnn::MkldnnMemory memory_view_from_dense_impl(
    const Tensor& tensor,
    DenseViewAccess access) {
  TORCH_CHECK(
      tensor.device().is_cpu(),
      "memory_view_from_dense expects CPU tensor input");
  TORCH_CHECK(
      tensor.layout() == Layout::Strided,
      "memory_view_from_dense expects dense tensor input");
  if (tensor.scalar_type() == ScalarType::Float) {
    return typed_mkldnn_memory_view_from_dense<float>(
        tensor, dnnl::memory::data_type::f32, access);
  } else if (tensor.scalar_type() == ScalarType::BFloat16) {
    return typed_mkldnn_memory_view_from_dense<BFloat16>(
        tensor, dnnl::memory::data_type::bf16, access);
  } else if (tensor.scalar_type() == ScalarType::Half) {
    return typed_mkldnn_memory_view_from_dense<Half>(
        tensor, dnnl::memory::data_type::f16, access);
  } else if (tensor.scalar_type() == ScalarType::Byte) {
    return {{tensor.sizes().vec(), dnnl::memory::data_type::u8, tensor.strides().vec()},
            access == DenseViewAccess::Const ? const_cast<void*>(tensor.const_data_ptr()) : tensor.mutable_data_ptr()};
  } else if (tensor.scalar_type() == ScalarType::Char) {
    return {{tensor.sizes().vec(), dnnl::memory::data_type::s8, tensor.strides().vec()},
            access == DenseViewAccess::Const ? const_cast<void*>(tensor.const_data_ptr()) : tensor.mutable_data_ptr()};
  } else if (tensor.scalar_type() == ScalarType::Float8_e4m3fn) {
    return {{tensor.sizes().vec(), dnnl::memory::data_type::f8_e4m3, tensor.strides().vec()},
            access == DenseViewAccess::Const ? const_cast<void*>(tensor.const_data_ptr()) : tensor.mutable_data_ptr()};
  } else if (tensor.scalar_type() == ScalarType::Float8_e5m2) {
    return {{tensor.sizes().vec(), dnnl::memory::data_type::f8_e5m2, tensor.strides().vec()},
            access == DenseViewAccess::Const ? const_cast<void*>(tensor.const_data_ptr()) : tensor.mutable_data_ptr()};
  } else {
    TORCH_CHECK(false, "memory_view_from_dense expects float/bfloat16/half/int8/fp8 tensor input", tensor.scalar_type());
  }
}

mkldnn::MkldnnMemory memory_view_from_dense_impl(
    const at::Tensor& tensor,
    const mkldnn::MkldnnMemory::desc& desc,
  DenseViewAccess access) {
  TORCH_CHECK(
      tensor.device().is_cpu(),
      "memory_view_from_dense expects CPU tensor input");
  TORCH_CHECK(
      tensor.layout() == at::Layout::Strided,
      "memory_view_from_dense expects dense tensor input");
  TORCH_CHECK(
      tensor.scalar_type() == at::ScalarType::Float ||
          tensor.scalar_type() == at::ScalarType::BFloat16 ||
          tensor.scalar_type() == at::ScalarType::Half,
      "memory_view_from_dense expects float, bfloat16 or half tensor input");
  if (tensor.scalar_type() == at::ScalarType::Float) {
    return typed_mkldnn_memory_view_from_dense<float>(tensor, desc, access);
  } else if (tensor.scalar_type() == at::ScalarType::BFloat16) {
    return typed_mkldnn_memory_view_from_dense<BFloat16>(tensor, desc, access);
  } else {
    return typed_mkldnn_memory_view_from_dense<Half>(tensor, desc, access);
  }
}

} // namespace

mkldnn::MkldnnMemory memory_view_from_dense(const Tensor& tensor) {
  return memory_view_from_dense_impl(tensor, DenseViewAccess::Mutable);
}

mkldnn::MkldnnMemory memory_view_from_const_dense(const Tensor& tensor) {
  return memory_view_from_dense_impl(tensor, DenseViewAccess::Const);
}

mkldnn::MkldnnMemory memory_view_from_dense(
    const at::Tensor& tensor,
    const mkldnn::MkldnnMemory::desc& desc) {
  return memory_view_from_dense_impl(tensor, desc, DenseViewAccess::Mutable);
}

mkldnn::MkldnnMemory memory_view_from_const_dense(
    const at::Tensor& tensor,
    const mkldnn::MkldnnMemory::desc& desc) {
  return memory_view_from_dense_impl(tensor, desc, DenseViewAccess::Const);
}

// Helper function for getting an MkldnnMemory out of an aten Tensor.
// Note in case the aten Tensor is a dense tensor, the returned
// MkldnnMemory is just a view of the storage of the aten dense tensor, so
// caller needs to make sure the aten dense tensor's lifetime is
// longer than the MkldnnMemory.
mkldnn::MkldnnMemory memory_from_tensor(const Tensor& tensor) {
  if (tensor.is_mkldnn()) {
    return memory_from_mkldnn(tensor);
  } else {
    return memory_view_from_dense(tensor);
  }
}

mkldnn::MkldnnMemory memory_from_const_tensor(const Tensor& tensor) {
  if (tensor.is_mkldnn()) {
    return memory_from_mkldnn(tensor);
  } else {
    return memory_view_from_const_dense(tensor);
  }
}

int set_verbose(int level) {
    return mkldnn::utils::set_verbose(level);
}

TORCH_LIBRARY_IMPL(mkldnn, MkldnnCPU, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("mkldnn::data_ptr"),
      TORCH_FN(data_ptr_from_mkldnn));
  m.impl(
      TORCH_SELECTIVE_NAME("mkldnn::_nbytes"),
      TORCH_FN(nbytes_from_mkldnn));
}

}

#endif // AT_MKLDNN_ENABLED()
