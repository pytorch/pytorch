#include <ATen/DLConvertor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <memory>
#include <type_traits>

using namespace std;
namespace at {

DLDataType getDLDataType(const Tensor& t) {
  DLDataType dtype;
  dtype.lanes = 1;
  dtype.bits = t.element_size() * 8;
  switch (t.scalar_type()) {
    case ScalarType::UInt1:
    case ScalarType::UInt2:
    case ScalarType::UInt3:
    case ScalarType::UInt4:
    case ScalarType::UInt5:
    case ScalarType::UInt6:
    case ScalarType::UInt7:
    case ScalarType::Byte:
    case ScalarType::UInt16:
    case ScalarType::UInt32:
    case ScalarType::UInt64:
      dtype.code = DLDataTypeCode::kDLUInt;
      break;
    case ScalarType::Int1:
    case ScalarType::Int2:
    case ScalarType::Int3:
    case ScalarType::Int4:
    case ScalarType::Int5:
    case ScalarType::Int6:
    case ScalarType::Int7:
    case ScalarType::Char:
      dtype.code = DLDataTypeCode::kDLInt;
      break;
    // NOLINTNEXTLINE(bugprone-branch-clone)
    case ScalarType::Double:
      dtype.code = DLDataTypeCode::kDLFloat;
      break;
    case ScalarType::Float:
      dtype.code = DLDataTypeCode::kDLFloat;
      break;
    // NOLINTNEXTLINE(bugprone-branch-clone)
    case ScalarType::Int:
      dtype.code = DLDataTypeCode::kDLInt;
      break;
    case ScalarType::Long:
      dtype.code = DLDataTypeCode::kDLInt;
      break;
    case ScalarType::Short:
      dtype.code = DLDataTypeCode::kDLInt;
      break;
    case ScalarType::Half:
      dtype.code = DLDataTypeCode::kDLFloat;
      break;
    case ScalarType::Bool:
      dtype.code = DLDataTypeCode::kDLBool;
      break;
    case ScalarType::ComplexHalf:
    case ScalarType::ComplexFloat:
    case ScalarType::ComplexDouble:
      dtype.code = DLDataTypeCode::kDLComplex;
      break;
    case ScalarType::BComplex32:
        TORCH_CHECK_BUFFER(false, "BComplex32 type is not supported by dlpack");
    case ScalarType::Float8_e5m3fnu:
      TORCH_CHECK_BUFFER(
          false, "Float8_e5m3fnu type is not supported by dlpack");
    case ScalarType::BFloat16:
      dtype.code = DLDataTypeCode::kDLBfloat;
      break;
    // TODO(#146647): use macro here instead of spelling out each shell dtype
    case ScalarType::Float8_e5m2:
      dtype.code = DLDataTypeCode::kDLFloat8_e5m2;
      break;
    case ScalarType::Float8_e5m2fnuz:
      dtype.code = DLDataTypeCode::kDLFloat8_e5m2fnuz;
      break;
    case ScalarType::Float8_e4m3fn:
      dtype.code = DLDataTypeCode::kDLFloat8_e4m3fn;
      break;
    case ScalarType::Float8_e4m3fnuz:
      dtype.code = DLDataTypeCode::kDLFloat8_e4m3fnuz;
      break;
    case ScalarType::Float8_e8m0fnu:
      dtype.code = DLDataTypeCode::kDLFloat8_e8m0fnu;
      break;
    case ScalarType::Float4_e2m1fn_x2:
      dtype.code = DLDataTypeCode::kDLFloat4_e2m1fn;
      dtype.lanes = 2;
      dtype.bits = 4;
      break;
    case ScalarType::Float6_e2m3fn_x4:
      dtype.code = DLDataTypeCode::kDLFloat6_e2m3fn;
      dtype.lanes = 4;
      dtype.bits = 6;
      break;
    case ScalarType::QInt8:
    case ScalarType::QUInt8:
    case ScalarType::QInt32:
    case ScalarType::QUInt4x2:
    case ScalarType::QUInt2x4:
      TORCH_CHECK_BUFFER(false, "QUInt/QInt types are not supported by dlpack");
    case ScalarType::Bits1x8:
    case ScalarType::Bits2x4:
    case ScalarType::Bits4x2:
    case ScalarType::Bits8:
    case ScalarType::Bits16:
      TORCH_CHECK_BUFFER(false, "Bit types are not supported by dlpack");
    case ScalarType::Undefined:
      TORCH_CHECK_BUFFER(false, "Undefined is not a valid ScalarType");
    case ScalarType::NumOptions:
      TORCH_CHECK_BUFFER(false, "NumOptions is not a valid ScalarType");
  }
  return dtype;
}

DLDevice torchDeviceToDLDevice(at::Device device) {
  DLDevice ctx;

  ctx.device_id =
      (device.is_cuda() || device.is_xpu() || device.is_privateuseone() ||
       device.is_mtia())
      ? static_cast<int32_t>(static_cast<unsigned char>(device.index()))
      : 0;

  switch (device.type()) {
    case DeviceType::CPU:
      ctx.device_type = DLDeviceType::kDLCPU;
      break;
    case DeviceType::CUDA:
#ifdef USE_ROCM
      // ROCM, if enabled will look like cuda to PyTorch
      // while everyone else should see HIP
      ctx.device_type = DLDeviceType::kDLROCM;
#else
      ctx.device_type = DLDeviceType::kDLCUDA;
#endif
      break;
    case DeviceType::OPENCL:
      ctx.device_type = DLDeviceType::kDLOpenCL;
      break;
    case DeviceType::HIP:
      ctx.device_type = DLDeviceType::kDLROCM;
      break;
    case DeviceType::XPU:
      ctx.device_type = DLDeviceType::kDLOneAPI;
      break;
    case DeviceType::MAIA:
      ctx.device_type = DLDeviceType::kDLMAIA;
      break;
    case DeviceType::PrivateUse1:
      if (isPrivateUse1HooksRegistered()) {
        const auto& hooks = detail::getPrivateUse1Hooks();
        ctx.device_type = static_cast<DLDeviceType>(hooks.getDLDeviceType());
        TORCH_CHECK_BUFFER(
            ctx.device_type == kDLExtDev || ctx.device_type == kDLVulkan ||
                ctx.device_type == kDLVPI || ctx.device_type == kDLCUDAManaged ||
                ctx.device_type == kDLWebGPU || ctx.device_type == kDLHexagon ||
                ctx.device_type == kDLTrn,
            "PrivateUse1 getDLDeviceType() returned ",
            static_cast<int32_t>(ctx.device_type),
            "; expected kDLExtDev, kDLVulkan, kDLVPI, kDLCUDAManaged, "
            "kDLWebGPU, kDLHexagon, or kDLTrn");
        return ctx;
      }
      ctx.device_type = DLDeviceType::kDLExtDev;
      break;
    case DeviceType::MTIA:
      ctx.device_type = DLDeviceType::kDLExtDev;
      break;
    case DeviceType::MPS:
      ctx.device_type = DLDeviceType::kDLMetal;
      break;
    default:
      TORCH_CHECK_BUFFER(false, "Cannot pack tensors on " + device.str());
  }

  return ctx;
}

Device dlDeviceToTorchDevice(
    DLDeviceType type,
    c10::DeviceIndex index,
    void* data [[maybe_unused]]) {
  switch (type) {
    case DLDeviceType::kDLCPU:
      return at::Device(DeviceType::CPU);
#ifndef USE_ROCM
    // if we are compiled under HIP, we cannot do cuda
    case DLDeviceType::kDLCUDA:
      return at::Device(DeviceType::CUDA, index);
#endif
    case DLDeviceType::kDLOpenCL:
      return at::Device(DeviceType::OPENCL, index);
    case DLDeviceType::kDLROCM:
#ifdef USE_ROCM
      // this looks funny, we need to return CUDA here to masquerade
      return at::Device(DeviceType::CUDA, index);
#else
      return at::Device(DeviceType::HIP, index);
#endif
    case DLDeviceType::kDLOneAPI:
      return at::Device(DeviceType::XPU, index);
    case DLDeviceType::kDLMAIA:
      return at::Device(DeviceType::MAIA, index);
    case DLDeviceType::kDLExtDev:
      return at::Device(DeviceType::PrivateUse1, index);
    case DLDeviceType::kDLMetal:
      return at::Device(DeviceType::MPS, index);
    // These types have no built-in PyTorch mapping and may use PrivateUse1.
    case DLDeviceType::kDLVulkan:
    case DLDeviceType::kDLVPI:
    case DLDeviceType::kDLCUDAManaged:
    case DLDeviceType::kDLWebGPU:
    case DLDeviceType::kDLHexagon:
    case DLDeviceType::kDLTrn:
      if (isPrivateUse1HooksRegistered() &&
          detail::getPrivateUse1Hooks().getDLDeviceType() == type) {
        return Device(kPrivateUse1, index);
      }
      [[fallthrough]];
    default:
      TORCH_CHECK_BUFFER(
          false, "Unsupported device_type: ", std::to_string(type));
  }
}

ScalarType toScalarType(const DLDataType& dtype) {
  ScalarType stype = ScalarType::Undefined;
  if (dtype.code != DLDataTypeCode::kDLFloat4_e2m1fn &&
      dtype.code != DLDataTypeCode::kDLFloat6_e2m3fn) {
    TORCH_CHECK_BUFFER(
        dtype.lanes == 1,
        "ATen does not support lanes != 1 for dtype code", std::to_string(dtype.code));
  }
  switch (dtype.code) {
    case DLDataTypeCode::kDLUInt:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Byte;
          break;
        case 16:
          stype = ScalarType::UInt16;
          break;
        case 32:
          stype = ScalarType::UInt32;
          break;
        case 64:
          stype = ScalarType::UInt64;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kUInt bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLInt:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Char;
          break;
        case 16:
          stype = ScalarType::Short;
          break;
        case 32:
          stype = ScalarType::Int;
          break;
        case 64:
          stype = ScalarType::Long;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kInt bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat:
      switch (dtype.bits) {
        case 16:
          stype = ScalarType::Half;
          break;
        case 32:
          stype = ScalarType::Float;
          break;
        case 64:
          stype = ScalarType::Double;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kFloat bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLBfloat:
      switch (dtype.bits) {
        case 16:
          stype = ScalarType::BFloat16;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kFloat bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLComplex:
      switch (dtype.bits) {
        case 32:
          stype = ScalarType::ComplexHalf;
          break;
        case 64:
          stype = ScalarType::ComplexFloat;
          break;
        case 128:
          stype = ScalarType::ComplexDouble;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kFloat bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLBool:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Bool;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLBool bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat8_e5m2:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Float8_e5m2;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat8_e5m2 bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat8_e5m2fnuz:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Float8_e5m2fnuz;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat8_e5m2fnuz bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat8_e4m3fn:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Float8_e4m3fn;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat8_e4m3fn bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat8_e4m3fnuz:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Float8_e4m3fnuz;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat8_e4m3fnuz bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat8_e8m0fnu:
      switch (dtype.bits) {
        case 8:
          stype = ScalarType::Float8_e8m0fnu;
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat8_e8m0fnu bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat4_e2m1fn:
      switch (dtype.bits) {
        case 4:
          switch (dtype.lanes) {
            case 2:
              stype = ScalarType::Float4_e2m1fn_x2;
              break;
            default:
              TORCH_CHECK_BUFFER(
                false, "Unsupported kDLFloat4_e2m1fn lanes ", std::to_string(dtype.lanes));
          }
          break;
        default:
          TORCH_CHECK_BUFFER(
              false, "Unsupported kDLFloat4_e2m1fn bits ", std::to_string(dtype.bits));
      }
      break;
    case DLDataTypeCode::kDLFloat6_e2m3fn:
      TORCH_CHECK_BUFFER(
          dtype.bits == 6 && dtype.lanes == 4,
          "Unsupported kDLFloat6_e2m3fn bits ", std::to_string(dtype.bits),
          " lanes ", std::to_string(dtype.lanes), "; only bits=6, lanes=4 is supported");
      stype = ScalarType::Float6_e2m3fn_x4;
      break;
    default:
      TORCH_CHECK_BUFFER(false, "Unsupported code ", std::to_string(dtype.code));
  }
  return stype;
}


namespace {

// DLPack has no way to represent the lazy conjugate or negative bits, so
// exporting such a tensor would silently hand the consumer the unconjugated
// or non-negated data. Tensor.__dlpack__ rejects the conjugate bit in Python,
// but the DLPack exchange API calls the converters below directly, and
// neither path checked the negative bit. See
// https://github.com/pytorch/pytorch/issues/209926.
void checkNoConjugateOrNegativeBit(const Tensor& src) {
  TORCH_CHECK_BUFFER(
      !src.is_conj(), "Can't export tensors with the conjugate bit set");
  TORCH_CHECK_BUFFER(
      !src.is_neg(), "Can't export tensors with the negative bit set");
}

int64_t toStorageOffset(int64_t byte_offset, ScalarType stype) {
  if (byte_offset == 0) {
    return 0;
  }
  const auto element_size = c10::elementSize(stype);
  TORCH_CHECK_VALUE(byte_offset % element_size == 0, "byte offset must be multiple of element size");
  return byte_offset / element_size;
}

// The templated classes below are needed for supporting both:
//   - DLManagedTensor
//   - DLManagedTensorVersioned
template <class T>
struct ATenDLMTensor {
  Tensor handle;
  T tensor{};
};

template <class T>
void deleter(T* arg) {
  delete static_cast<ATenDLMTensor<T>*>(arg->manager_ctx);
}

// Adds version information for DLManagedTensorVersioned.
// This is a no-op for the other types. read_only only applies to the versioned
// struct; the legacy DLManagedTensor has no flags field.
template <class T>
void fillVersion(T* tensor, bool read_only) {}

template <>
void fillVersion<DLManagedTensorVersioned>(
    DLManagedTensorVersioned* tensor,
    bool read_only) {
  tensor->flags = read_only ? DLPACK_FLAG_BITMASK_READ_ONLY : 0;
  tensor->version.major = DLPACK_MAJOR_VERSION;
  tensor->version.minor = DLPACK_MINOR_VERSION;
}

// This function returns a shared_ptr to memory managed DLpack tensor
// constructed out of ATen tensor. When read_only is set, the data is exported
// through const_data_ptr() (avoiding a copy-on-write materialization) and the
// DLPACK_FLAG_BITMASK_READ_ONLY flag is set on the versioned struct.
template <class T>
T* toDLPackImpl(const Tensor& src, bool read_only) {
  checkNoConjugateOrNegativeBit(src);
  auto atDLMTensor = std::make_unique<ATenDLMTensor<T>>();
  atDLMTensor->handle = src;
  atDLMTensor->tensor.manager_ctx = atDLMTensor.get();
  atDLMTensor->tensor.deleter = &deleter<T>;
  // DLTensor::data is a plain void*, so the read-only path const_casts away the
  // const from const_data_ptr(). This is safe: const_data_ptr() does not
  // materialize a copy-on-write tensor, and DLPACK_FLAG_BITMASK_READ_ONLY is
  // set on the versioned struct (see fillVersion) so the consumer is told not
  // to write through the pointer. The mutable path uses mutable_data_ptr().
  if (src.device().type()  == kMPS) {
      atDLMTensor->tensor.dl_tensor.data = read_only
          ? const_cast<void*>(src.storage().data())
          : src.storage().mutable_data();
      atDLMTensor->tensor.dl_tensor.byte_offset = src.storage_offset() * c10::elementSize(src.scalar_type());
  } else {
      atDLMTensor->tensor.dl_tensor.data = read_only
          ? const_cast<void*>(src.const_data_ptr())
          : src.mutable_data_ptr();
      atDLMTensor->tensor.dl_tensor.byte_offset = 0;
  }
  atDLMTensor->tensor.dl_tensor.device = torchDeviceToDLDevice(src.device());
  atDLMTensor->tensor.dl_tensor.ndim = static_cast<int32_t>(src.dim());
  atDLMTensor->tensor.dl_tensor.dtype = getDLDataType(src);
  atDLMTensor->tensor.dl_tensor.shape = const_cast<int64_t*>(src.sizes().data());
  atDLMTensor->tensor.dl_tensor.strides = const_cast<int64_t*>(src.strides().data());
  fillVersion(&atDLMTensor->tensor, read_only);

  return &(atDLMTensor.release()->tensor);
}

// Explicitly instantiate the template above for both classes.
template DLManagedTensor* toDLPackImpl<DLManagedTensor>(const Tensor&, bool);
template DLManagedTensorVersioned* toDLPackImpl<DLManagedTensorVersioned>(const Tensor&, bool);

// This function constructs a Tensor from a memory managed DLPack which
// may be represented as either: DLManagedTensor and DLManagedTensorVersioned.
template <class T>
at::Tensor fromDLPackImpl(T* src, std::function<void(void*)> deleter) {
  if (!deleter) {
    deleter = [src](void* self [[maybe_unused]]) {
      if (src->deleter) {
        src->deleter(src);
      }
    };
  }

  DLTensor& dl_tensor = src->dl_tensor;
  Device device = dlDeviceToTorchDevice(
      dl_tensor.device.device_type, dl_tensor.device.device_id, dl_tensor.data);
  ScalarType stype = toScalarType(dl_tensor.dtype);
  if constexpr (std::is_same_v<T, DLManagedTensorVersioned>) {
    TORCH_CHECK_BUFFER(
        dl_tensor.dtype.bits >= 8 ||
            !(src->flags & DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED),
        "Padded sub-byte DLPack tensors are not supported; ",
        toString(stype),
        " expects packed values");
  }

  if (!dl_tensor.strides) {
    TORCH_CHECK_VALUE(dl_tensor.byte_offset == 0, "Expected zero byte_offset");
    return at::from_blob(
        dl_tensor.data,
        IntArrayRef(dl_tensor.shape, dl_tensor.ndim),
        std::move(deleter),
        at::device(device).dtype(stype),
        {device});
  }
  return at::from_blob(
      dl_tensor.data,
      IntArrayRef(dl_tensor.shape, dl_tensor.ndim),
      IntArrayRef(dl_tensor.strides, dl_tensor.ndim),
      toStorageOffset(dl_tensor.byte_offset, stype),
      deleter,
      at::device(device).dtype(stype),
      {device});
}

// Explicitly instantiate the template above for both classes.
template at::Tensor fromDLPackImpl<DLManagedTensor>(DLManagedTensor* src, std::function<void(void*)> deleter);
template at::Tensor fromDLPackImpl<DLManagedTensorVersioned>(DLManagedTensorVersioned* src, std::function<void(void*)> deleter);

} // namespace

void toDLPackNonOwning(const Tensor& src, DLTensor* out, bool read_only) {
  checkNoConjugateOrNegativeBit(src);
  // Fill in the pre-allocated DLTensor struct with direct pointers
  // This is a non-owning conversion - the caller owns the tensor
  // and must keep it alive for the duration of DLTensor usage
  // See toDLPackImpl for why the read-only const_cast is safe, and for why MPS
  // exports the storage base plus a byte_offset instead of data_ptr().
  if (src.device().type() == kMPS) {
    out->data = read_only ? const_cast<void*>(src.storage().data())
                          : src.storage().mutable_data();
    out->byte_offset = src.storage_offset() * c10::elementSize(src.scalar_type());
  } else {
    out->data = read_only ? const_cast<void*>(src.const_data_ptr())
                          : src.mutable_data_ptr();
    out->byte_offset = 0;
  }
  out->device = torchDeviceToDLDevice(src.device());
  out->ndim = static_cast<int32_t>(src.dim());
  out->dtype = getDLDataType(src);
  // sizes() and strides() return pointers to TensorImpl's stable storage
  // which remains valid as long as the tensor is alive
  out->shape = const_cast<int64_t*>(src.sizes().data());
  out->strides = const_cast<int64_t*>(src.strides().data());
}

DLManagedTensor* toDLPack(const Tensor& src) {
  return toDLPackImpl<DLManagedTensor>(src, /*read_only=*/false);
}

DLManagedTensorVersioned* toDLPackVersioned(const Tensor& src) {
  return toDLPackImpl<DLManagedTensorVersioned>(src, /*read_only=*/false);
}

DLManagedTensorVersioned* toDLPackVersionedReadOnly(const Tensor& src) {
  return toDLPackImpl<DLManagedTensorVersioned>(src, /*read_only=*/true);
}

Tensor fromDLPack(DLManagedTensor* src, std::function<void(void*)> deleter) {
  return fromDLPackImpl<DLManagedTensor>(src, std::move(deleter));
}

Tensor fromDLPackVersioned(DLManagedTensorVersioned* src, std::function<void(void*)> deleter) {
  return fromDLPackImpl<DLManagedTensorVersioned>(src, std::move(deleter));
}

Tensor maybeCopyTensor(
    const Tensor& data,
    std::optional<DLDevice> optional_dl_device,
    std::optional<bool> copy) {
  bool force_copy = copy.has_value() && *copy;
  bool force_move = copy.has_value() && !*copy;

  if (optional_dl_device.has_value()) {
    auto device = at::dlDeviceToTorchDevice(
        optional_dl_device->device_type,
        static_cast<c10::DeviceIndex>(optional_dl_device->device_id),
        data.data_ptr());

    if (device.is_privateuseone()) {
      const auto export_type = torchDeviceToDLDevice(device).device_type;
      TORCH_CHECK_BUFFER(
          optional_dl_device->device_type == export_type,
          "Requested DLPack device type ",
          static_cast<int32_t>(optional_dl_device->device_type),
          " does not match PrivateUse1 export device type ",
          static_cast<int32_t>(export_type));
    }

    if (device != data.device()) {
      TORCH_CHECK_VALUE(
          !force_move,
          "cannot move (i.e. copy=False) tensor from ",
          data.device(),
          " to ",
          device,
          " without copying.");
      return data.to(device);
    }
  }

  if (force_copy) {
    return data.clone();
  }

  return data;
}

} // namespace at
