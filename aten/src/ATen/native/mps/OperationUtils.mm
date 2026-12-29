//  Copyright © 2022 Apple Inc.
#include <ATen/core/TensorBase.h>
#include <ATen/native/mps/MetalShaderLibrary.h>
#include <c10/metal/common.h>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string_view>
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/TensorIterator.h>
#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/native/mps/Copy.h>
#include <ATen/native/mps/MPSGraphSequoiaOps.h>
#include <ATen/native/mps/OperationUtils.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <utility>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/scalar_tensor.h>
#endif

#include <c10/util/env.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>

namespace at::native::mps {
/**
 * Computes distance from lowest to highest element offset in given tensor.
 */
size_t compute_storage_numel_distance(const TensorBase& t) {
  size_t rc = 1;
  if (t.numel() == 0) {
    return 0;
  }
  for (const auto i : c10::irange(t.dim())) {
    assert(t.size(i) > 0);
    rc += (t.size(i) - 1) * t.stride(i);
  }
  return rc;
}

void runMPSGraph(MPSStream* mpsStream, MPSGraph* mpsGraph, NSDictionary* feeds, NSDictionary* results) {
  mpsStream->executeMPSGraph(mpsGraph, feeds, results, SyncType::COMMIT_ADAPTIVE);
}

MPSDataType getMPSDataType(ScalarType scalar_type) {
  switch (scalar_type) {
    case ScalarType::Float:
      return MPSDataTypeFloat32;
    case ScalarType::Half:
      return MPSDataTypeFloat16;
    case ScalarType::BFloat16:
      return MPSDataTypeBFloat16;
    case ScalarType::Int:
      return MPSDataTypeInt32;
    case ScalarType::Long:
      return MPSDataTypeInt64;
    case ScalarType::Short:
      return MPSDataTypeInt16;
    case ScalarType::Char:
      return MPSDataTypeInt8;
    case ScalarType::Byte:
      return MPSDataTypeUInt8;
    case ScalarType::Bool:
      return MPSDataTypeBool;
    case ScalarType::Double:
      TORCH_CHECK_TYPE(false,
                       "Cannot convert a float64 Tensor to MPS as the MPS framework doesn't support float64. "
                       "Please use float32 instead.")
    case ScalarType::ComplexHalf:
      return MPSDataTypeComplexFloat16;
    case ScalarType::ComplexFloat:
      return MPSDataTypeComplexFloat32;
    // Unsigned types
    case ScalarType::UInt64:
      return MPSDataTypeUInt64;
    case ScalarType::UInt32:
      return MPSDataTypeUInt32;
    case ScalarType::UInt16:
      return MPSDataTypeUInt16;
    default:
      TORCH_CHECK_TYPE(
          false, "Trying to convert ", scalar_type, " to the MPS backend but it does not have support for that dtype.")
  }
}

MPSDataType getMPSScalarType(ScalarType scalar_type) {
  switch (scalar_type) {
    // This is an intentional fallthrough supporting Double for Scalar
    // types as they are casted to Float32 currently.
    case ScalarType::Double:
    case ScalarType::Float:
      return MPSDataTypeFloat32;
    case ScalarType::Half:
      return MPSDataTypeFloat16;
    case ScalarType::BFloat16:
      return MPSDataTypeBFloat16;
    case ScalarType::Int:
      return MPSDataTypeInt32;
    case ScalarType::Long:
      return MPSDataTypeInt64;
    case ScalarType::Short:
      return MPSDataTypeInt16;
    case ScalarType::Char:
      return MPSDataTypeInt8;
    case ScalarType::Byte:
      return MPSDataTypeUInt8;
    case ScalarType::Bool:
      return MPSDataTypeBool;
    case ScalarType::ComplexHalf:
      return MPSDataTypeComplexFloat16;
    // This is an intentional fallthrough supporting ComplexDouble for Scalar
    // types as they are casted to Complex64 currently.
    case ScalarType::ComplexDouble:
    case ScalarType::ComplexFloat:
      return MPSDataTypeComplexFloat32;
    // Unsigned types
    case ScalarType::UInt64:
      return MPSDataTypeUInt64;
    case ScalarType::UInt32:
      return MPSDataTypeUInt32;
    case ScalarType::UInt16:
      return MPSDataTypeUInt16;
    default:
      TORCH_CHECK_TYPE(
          false, "Trying to convert ", scalar_type, " to the MPS backend but it does not have support for that dtype.")
  }
}

// use short_name to avoid getting extra long cached graph keys with ops such as cat_out(), etc.
std::string getMPSTypeString(ScalarType scalar_type, bool short_name) {
  switch (scalar_type) {
    case ScalarType::Double:
    case ScalarType::Float:
      return short_name ? "f32" : "Float32";
    case ScalarType::Half:
      return short_name ? "f16" : "Float16";
    case ScalarType::BFloat16:
      return short_name ? "bf16" : "BFloat16";
    case ScalarType::Float8_e4m3fn:
      return short_name ? "f8e4m3fn" : "Float8E4M3FN";
    case ScalarType::Int:
      return short_name ? "i32" : "Int32";
    case ScalarType::Long:
      return short_name ? "i64" : "Int64";
    case ScalarType::Short:
      return short_name ? "i16" : "Int16";
    case ScalarType::Char:
      return short_name ? "i8" : "Int8";
    case ScalarType::Byte:
      return short_name ? "u8" : "UInt8";
    case ScalarType::Bool:
      return short_name ? "b8" : "Bool";
    case ScalarType::ComplexHalf:
      return short_name ? "c16" : "ComplexFloat16";
    case ScalarType::ComplexFloat:
      return short_name ? "c32" : "ComplexFloat32";
    // Unsigned types
    case ScalarType::UInt64:
      return short_name ? "u64" : "UInt64";
    case ScalarType::UInt32:
      return short_name ? "u32" : "UInt32";
    case ScalarType::UInt16:
      return short_name ? "u16" : "UInt16";
    default:
      return "Undefined";
  }
}

static MTLDataType scalarToMetalDataType(ScalarType type) {
  switch (type) {
    case kBool:
      return MTLDataTypeBool;
    case kChar:
      return MTLDataTypeChar;
    case kByte:
      return MTLDataTypeUChar;
    case kShort:
      return MTLDataTypeShort;
    case kUInt16:
      return MTLDataTypeUShort;
    case kInt:
      return MTLDataTypeInt;
    case kUInt32:
      return MTLDataTypeUInt;
    case kLong:
      return MTLDataTypeLong;
    case kUInt64:
      return MTLDataTypeULong;
    case kHalf:
      return MTLDataTypeHalf;
    case kBFloat16:
      return MTLDataTypeBFloat;
    case kFloat:
    case kDouble:
      return MTLDataTypeFloat;
    case kComplexHalf:
      return MTLDataTypeHalf2;
    case kComplexFloat:
    case kComplexDouble:
      return MTLDataTypeFloat2;
    default:
      TORCH_CHECK(false, "Unsupported Metal function constant type: ", type);
  }
}

std::string scalarToMetalTypeString(const c10::ScalarType& scalar_type) {
  switch (scalar_type) {
    case ScalarType::Float:
      return "float";
    case ScalarType::Half:
      return "half";
    case ScalarType::BFloat16:
      return "bfloat";
    case ScalarType::Float8_e4m3fn:
      return "float8_e4m3fn";
    case ScalarType::Float8_e8m0fnu:
      return "float8_e8m0fnu";
    case ScalarType::Int:
      return "int";
    case ScalarType::Long:
      return "long";
    case ScalarType::Short:
      return "short";
    case ScalarType::Char:
      return "char";
    case ScalarType::Byte:
      return "uchar";
    case ScalarType::Bool:
      return "bool";
    case ScalarType::ComplexHalf:
      return "half2";
    case ScalarType::ComplexFloat:
      return "float2";
    // Unsigned types
    case ScalarType::UInt64:
      return "ulong";
    case ScalarType::UInt32:
      return "uint";
    case ScalarType::UInt16:
      return "ushort";
    default:
      TORCH_CHECK(false, "Undefined type ", scalar_type);
      return "Undefined";
  }
}

static NSArray<NSNumber*>* getTensorAxes(int64_t ndim) {
  auto axes = [NSMutableArray<NSNumber*> arrayWithCapacity:ndim];
  for (const auto i : c10::irange(ndim)) {
    axes[i] = [NSNumber numberWithInteger:i];
  }
  return axes;
}

NSArray<NSNumber*>* getTensorAxes(const TensorBase& t) {
  return getTensorAxes(t.dim());
}

static NSArray<NSNumber*>* getTensorAxes(const IntArrayRef& sizes) {
  return getTensorAxes(sizes.size());
}

NSArray<NSNumber*>* getTensorAxes(const IntArrayRef& sizes, OptionalIntArrayRef dim) {
  if (dim.has_value() && !dim.value().empty()) {
    IntArrayRef dimValues = dim.value();
    int ndim = dimValues.size();
    auto axes = [NSMutableArray<NSNumber*> arrayWithCapacity:ndim];
    for (const auto i : c10::irange(ndim)) {
      axes[i] = [NSNumber numberWithInteger:dimValues[i]];
    }

    return axes;
  }

  return getTensorAxes(sizes);
}

std::string getArrayRefString(const IntArrayRef s) {
  return fmt::to_string(fmt::join(s, ","));
}

std::string getTensorsStringKey(const TensorList& tensors, bool short_dtype, bool exclude_shape) {
  fmt::basic_memory_buffer<char, 100> buffer;
  auto buf_iterator = std::back_inserter(buffer);

  for (const Tensor& tensor : tensors) {
    fmt::format_to(buf_iterator, ":");
    if (tensor.defined()) {
      fmt::format_to(buf_iterator, "{}[", getMPSTypeString(tensor.scalar_type(), short_dtype));
      if (tensor.dim() == 0) {
        fmt::format_to(buf_iterator, "Scalar");
      } else {
        if (exclude_shape) {
          fmt::format_to(buf_iterator, "-1");
        } else {
          fmt::format_to(buf_iterator, "{}", getArrayRefString(tensor.sizes()));
        }
      }
      fmt::format_to(buf_iterator, "]");
      if (tensor.is_conj()) {
        fmt::format_to(buf_iterator, "_conj");
      }
    } else {
      fmt::format_to(buf_iterator, "Undefined");
    }
  }
  return fmt::to_string(buffer);
}

Tensor getTensorView(const Tensor& t, MPSShape* shape) {
  std::vector<int64_t> res;
  res.reserve([shape count]);
  for (NSNumber* elem in shape) {
    res.push_back(elem.longLongValue);
  }
  IntArrayRef r = IntArrayRef(res);
  return t.view(res);
}

MPSShape* getMPSShape(const TensorBase& t, c10::MemoryFormat memory_format) {
  return getMPSShape(t.sizes(), memory_format);
}

MPSShape* getMPSShape(IntArrayRef sizes, c10::MemoryFormat memory_format) {
  if (memory_format == MemoryFormat::ChannelsLast) {
    TORCH_INTERNAL_ASSERT(sizes.size() == 4, "ChannelsLast memory format must have 4 dimensions!");
    const NSUInteger N = sizes[0];
    const NSUInteger C = sizes[1];
    const NSUInteger H = sizes[2];
    const NSUInteger W = sizes[3];
    return @[ @(N), @(H), @(W), @(C) ];
  }
  if (memory_format == MemoryFormat::ChannelsLast3d) {
    TORCH_INTERNAL_ASSERT(sizes.size() == 5, "ChannelsLast3d memory format must have 5 dimensions!");
    const NSUInteger N = sizes[0];
    const NSUInteger C = sizes[1];
    const NSUInteger D = sizes[2];
    const NSUInteger H = sizes[3];
    const NSUInteger W = sizes[4];
    return @[ @(N), @(D), @(H), @(W), @(C) ];
  }
  const int sz = sizes.size();
  const int sz_ = (sz > 0) ? sz : 1;

  std::vector<NSNumber*> numbers(sz_);

  for (int i = 0; i < sz_; i++) {
    NSInteger sz_i = (i < sz) ? sizes[i] : 1;
    NSNumber* number = [NSNumber numberWithInteger:sz_i];
    numbers[i] = number;
  }
  return [NSArray arrayWithObjects:numbers.data() count:numbers.size()];
}

static std::vector<int64_t> getSortedStrides(const IntArrayRef& s) {
  std::vector<int64_t> idx(s.size());
  iota(idx.begin(), idx.end(), 0);
  sort(idx.begin(), idx.end(), [&s](size_t i1, size_t i2) { return s[i1] > s[i2]; });

  return idx;
}

static std::vector<int64_t> inversePermutation(const std::vector<int64_t>& permuteOrder) {
  auto size = permuteOrder.size();
  std::vector<int64_t> inversePerm(permuteOrder.size());

  for (int i = 0; i < size; i++) {
    inversePerm[permuteOrder[i]] = i;
  }
  return inversePerm;
}

static MPSNDArray* permuteNDArray(MPSNDArray* inArray, const std::vector<int64_t>& permuteOrder_) {
  auto permuteOrder = inversePermutation(permuteOrder_);
  NSUInteger srcRank = [inArray numberOfDimensions];
  if (srcRank != permuteOrder.size()) {
    TORCH_INTERNAL_ASSERT(false);
    return nil;
  }
  std::vector<NSUInteger> dimensionOrder(srcRank);
  std::iota(std::begin(dimensionOrder), std::end(dimensionOrder), 0);
  MPSNDArrayDescriptor* desc = [inArray descriptor];

  for (int64_t i = srcRank - 1; i >= 0; i--) {
    NSUInteger axis = permuteOrder[i];
    auto axisIter = std::find(dimensionOrder.begin(), dimensionOrder.end(), axis);
    NSUInteger axis1 = srcRank - i - 1;
    NSUInteger axis2 = dimensionOrder.end() - axisIter - 1;
    iter_swap(dimensionOrder.begin() + i, axisIter);
    if (axis1 != axis2) {
      [desc transposeDimension:axis1 withDimension:axis2];
    }
  }
  C10_CLANG_DIAGNOSTIC_PUSH()
#if C10_CLANG_HAS_WARNING("-Wnonnull")
  C10_CLANG_DIAGNOSTIC_IGNORE("-Wnonnull")
#endif
  MPSNDArray* result = [inArray arrayViewWithCommandBuffer:nil descriptor:desc aliasing:MPSAliasingStrategyShallAlias];
  C10_CLANG_DIAGNOSTIC_POP()

  TORCH_INTERNAL_ASSERT(result != nil);
  return result;
}

// Should be called before initWithBuffer to prevent hard crashes with
// '[MPSNDArray initWithDevice:descriptor:isTextureBacked:] Error: NDArray dimension length > INT_MAX'
static void check_mps_shape(MPSShape* shape) {
  for (NSNumber* elem in shape) {
    const auto val = [elem longValue];
    TORCH_CHECK(std::in_range<int32_t>(val), "MPSGraph does not support tensor dims larger than INT_MAX");
  }
}

bool isTooLargeForMPSGraph(const Tensor& tensor, bool useMPSStridedAPI, bool checkLinearOffset) {
  if ((!tensor.is_contiguous() || tensor.storage_offset()) && useMPSStridedAPI) {
    auto storage_numel = tensor.storage().nbytes() / tensor.element_size() - tensor.storage_offset();
    if (!std::in_range<int32_t>(storage_numel)) {
      return true;
    }
  }
  // checkLinearOffset also requires the largest linear offset
  // sum(stride[d] * (size[d] - 1)) to fit in int32, for kernels indexing in int32.
  const bool check_offset = checkLinearOffset && tensor.numel() > 0;
  int64_t max_linear_offset = 0;
  for (const auto dim : c10::irange(tensor.dim())) {
    const auto size = tensor.size(dim);
    if (!std::in_range<int32_t>(size)) {
      return true;
    }
    if (check_offset) {
      max_linear_offset += tensor.stride(dim) * (size - 1);
    }
  }
  if (check_offset && !std::in_range<int32_t>(max_linear_offset)) {
    return true;
  }
  return false;
}

MPSNDArray* getMPSNDArray(const TensorBase& t, MPSShape* sizes, MPSShape* strides) {
  id<MTLBuffer> srcBuf = getMTLBufferStorage(t);

  MPSDataType mpsDataType = getMPSDataType(t.scalar_type());
  MPSNDArrayDescriptor* srcTensorDesc = [MPSNDArrayDescriptor descriptorWithDataType:mpsDataType shape:sizes];
  srcTensorDesc.preferPackedRows = YES;
  check_mps_shape(sizes);
  MPSNDArray* srcNDArray = [[[MPSNDArray alloc] initWithBuffer:srcBuf
                                                        offset:t.storage_offset() * t.element_size()
                                                    descriptor:srcTensorDesc] autorelease];
  if (strides != nil) {
    srcNDArray = getStridedMPSNDArray(t, srcNDArray);
  }
  return srcNDArray;
}

MPSNDArray* getMPSNDArray(const TensorBase& t, const IntArrayRef& sizes, const IntArrayRef& strides) {
  return getMPSNDArray(t, getMPSShape(sizes.empty() ? t.sizes() : sizes), strides.empty() ? nil : getMPSShape(strides));
}

MPSNDArray* getStridedMPSNDArray(const TensorBase& src, MPSNDArray* srcNDArray) {
  auto strides = src.strides();
  auto sizes = src.sizes();
  auto nStrides = strides.size();
  auto nonZeroStrides = src.strides();
  auto sortedStridesIndices = getSortedStrides(nonZeroStrides);

  NSMutableArray<NSNumber*>* sortedStridesShape = [NSMutableArray arrayWithCapacity:nStrides];
  NSMutableArray<NSNumber*>* sortedMPSShape = [NSMutableArray arrayWithCapacity:nStrides];
  for (const auto i : c10::irange(nStrides)) {
    sortedStridesShape[i] = [NSNumber numberWithInteger:nonZeroStrides[sortedStridesIndices[i]]];
    sortedMPSShape[i] = [NSNumber numberWithInteger:sizes[sortedStridesIndices[i]]];
  }
  MPSShape* originalSortedMPSShape = sortedMPSShape;
  MPSShape* originalSortedStridesShape = sortedStridesShape;
  bool hasNonZeroStrides = nStrides == 0 ? false : nonZeroStrides[sortedStridesIndices[nStrides - 1]] != 1;
  if (hasNonZeroStrides) {
    originalSortedMPSShape = [[sortedMPSShape copy] autorelease];
    originalSortedStridesShape = [[sortedStridesShape copy] autorelease];
    [sortedStridesShape addObject:[NSNumber numberWithInteger:1]];
    [sortedMPSShape addObject:[NSNumber numberWithInteger:1]];
  }
  if (nStrides == 0) {
    originalSortedMPSShape = getMPSShape(src);
    originalSortedStridesShape = getMPSShape(src.strides());
  }

  srcNDArray = [srcNDArray arrayViewWithShape:sortedMPSShape strides:sortedStridesShape];
  if (hasNonZeroStrides) {
    MPSNDArrayIdentity* identity =
        [[[MPSNDArrayIdentity alloc] initWithDevice:MPSDevice::getInstance()->device()] autorelease];
    srcNDArray = [identity reshapeWithCommandBuffer:nil
                                        sourceArray:srcNDArray
                                              shape:originalSortedMPSShape
                                   destinationArray:nil];
  }
  TORCH_INTERNAL_ASSERT(srcNDArray);

  srcNDArray = permuteNDArray(srcNDArray, sortedStridesIndices);
  TORCH_INTERNAL_ASSERT(srcNDArray);

  return srcNDArray;
}

Placeholder::Placeholder(MPSGraphTensor* mpsGraphTensor, MPSNDArray* mpsNDArray) {
  _placeholder = mpsGraphTensor;
  _value = [[[MPSGraphTensorData alloc] initWithMPSNDArray:mpsNDArray] autorelease];
}

Placeholder::Placeholder(MPSGraphTensor* mpsGraphTensor,
                         const Tensor& src,
                         MPSShape* mpsShape_,
                         bool gatherTensorData,
                         MPSDataType dataType,
                         bool useMPSStridedAPI)
    : _tensor(src) {
  TORCH_CHECK(src.is_mps(), "Placeholder storage has not been allocated on MPS device!");
  // extract the pointer to MTLBuffer from the Tensor's storage
  id<MTLBuffer> srcBuf = getMTLBufferStorage(src);

  if (!useMPSStridedAPI) {
    if ((!src.is_contiguous() || src.storage_offset()) && gatherTensorData) {
      // Materialize the view; "_tensor" retains it for as long as other ops use it. Carrying src's
      // conj/neg bits over makes the copy a plain restride, so the bits stay lazy for the ops below
      // that inspect them instead of being resolved into the buffer twice.
      Tensor gathered = at::empty(src.sizes(), src.options());
      gathered._set_conj(src.is_conj());
      gathered._set_neg(src.is_neg());
      copy_cast_kernel_mps(gathered, src);
      _tensor = gathered;
      srcBuf = getMTLBufferStorage(_tensor);
    }
  }

  // tensor.numel() could be zero, but tensor is valid as long as the buffer size is non-zero.
  // if buffer size is zero in here, it's not a user error. It could be a missing check for
  // tensor.numel() == 0 in our internal implementations of ops.
  TORCH_INTERNAL_ASSERT([srcBuf length] > 0, "Placeholder tensor is empty!");
  if (dataType == MPSDataTypeInvalid) {
    const auto scalar_type = _tensor.scalar_type();
    dataType = _tensor.dim() == 0 ? getMPSScalarType(scalar_type) : getMPSDataType(scalar_type);
  }

  // Tensor is contiguous and has no storage offset.
  // Wrap it directly inside MPSGraphTensorData
  if ((_tensor.is_contiguous() && !_tensor.storage_offset()) || !useMPSStridedAPI) {
    auto shape = mpsShape_ ? mpsShape_ : getMPSShape(_tensor);
    check_mps_shape(shape);
    if (!_tensor.storage_offset()) {
      _value = [[[MPSGraphTensorData alloc] initWithMTLBuffer:srcBuf shape:shape dataType:dataType] autorelease];
    } else {
      // initWithMTLBuffer:shape:dataType: has no offset parameter; use MPSNDArray to apply storage_offset.
      // This arises e.g. for channels_last tensors with a non-zero storage offset (gatherTensorData=false path).
      MPSNDArrayDescriptor* desc = [MPSNDArrayDescriptor descriptorWithDataType:dataType shape:shape];
      desc.preferPackedRows = YES;
      MPSNDArray* ndArray = [[[MPSNDArray alloc] initWithBuffer:srcBuf
                                                         offset:_tensor.storage_offset() * _tensor.element_size()
                                                     descriptor:desc] autorelease];
      TORCH_INTERNAL_ASSERT(ndArray);
      _value = [[[MPSGraphTensorData alloc] initWithMPSNDArray:ndArray] autorelease];
    }
  } else {
    IntArrayRef view_shape;
    if (mpsShape_) {
      _tensor = getTensorView(src, mpsShape_);
    }

    MPSShape* mpsShape = getMPSShape(_tensor);
    MPSShape* mpsStrides = getMPSShape(_tensor.strides());
    check_mps_shape(mpsShape);

    auto storage_numel = src.storage().nbytes() / src.element_size() - src.storage_offset();
    TORCH_CHECK(std::in_range<int32_t>(storage_numel), "MPSGraph does not support tensor dims larger than INT_MAX");
    MPSNDArrayDescriptor* srcTensorDesc = [MPSNDArrayDescriptor descriptorWithDataType:dataType
                                                                                 shape:@[ @(storage_numel) ]];
    srcTensorDesc.preferPackedRows = YES;
    MPSNDArray* srcNDArray = [[[MPSNDArray alloc] initWithBuffer:srcBuf
                                                          offset:src.storage_offset() * src.element_size()
                                                      descriptor:srcTensorDesc] autorelease];
    TORCH_INTERNAL_ASSERT(srcNDArray);
    if (src.dim() != 0) {
      srcNDArray = getStridedMPSNDArray(_tensor, srcNDArray);
    } else {
      bool needsReshape = false;
      NSMutableArray* mpsExpandedShape = nil;
      NSMutableArray* mpsExpandedStrides = nil;

      if (src.dim() > 0 && src.stride(-1) != 1) {
        needsReshape = true;
        mpsExpandedShape = [NSMutableArray arrayWithArray:mpsShape];
        mpsExpandedStrides = [NSMutableArray arrayWithArray:mpsStrides];
        [mpsExpandedShape addObject:@1];
        [mpsExpandedStrides addObject:@1];
      }
      srcNDArray = [srcNDArray arrayViewWithShape:needsReshape ? mpsExpandedShape : getMPSShape(src)
                                          strides:needsReshape ? mpsExpandedStrides : getMPSShape(src.strides())];
      TORCH_INTERNAL_ASSERT(srcNDArray);

      if (needsReshape) {
        MPSNDArrayIdentity* identity =
            [[[MPSNDArrayIdentity alloc] initWithDevice:MPSDevice::getInstance()->device()] autorelease];
        srcNDArray = [identity reshapeWithCommandBuffer:nil sourceArray:srcNDArray shape:mpsShape destinationArray:nil];
      }
      TORCH_INTERNAL_ASSERT(srcNDArray);
    }
    _value = [[[MPSGraphTensorData alloc] initWithMPSNDArray:srcNDArray] autorelease];
  }

  TORCH_INTERNAL_ASSERT(_value);
  _placeholder = mpsGraphTensor;
}

MPSGraphTensorData* getMPSGraphTensorData(MPSGraph* mpsGraph, MPSStream* mpsStream, const TensorBase& tensor) {
  auto mpsShape = getMPSShape(tensor);
  auto dataType = getMPSDataType(tensor.scalar_type());

  MPSGraphTensorData* result = nil;
  if (tensor.numel() > 0) {
    id<MTLBuffer> buf = getMTLBufferStorage(tensor);
    result = [[[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:mpsShape dataType:dataType] autorelease];
  } else {
    // create empty NDArray
    MPSNDArrayDescriptor* desc = [MPSNDArrayDescriptor descriptorWithDataType:dataType shape:mpsShape];
    MPSNDArray* emptyArray = [[[MPSNDArray alloc] initWithDevice:mpsStream->device() descriptor:desc] autorelease];
    result = [[[MPSGraphTensorData alloc] initWithMPSNDArray:emptyArray] autorelease];
  }
  TORCH_INTERNAL_ASSERT(result);
  return result;
}

MPSScalar getMPSScalar(const Scalar& scalar, ScalarType type) {
  // All integral (and bool) types share the union's `i` member; the tag selects the C++ type to narrow to.
  auto intScalar = [&](auto tag) -> MPSScalar {
    using T = decltype(tag);
    return {.size = sizeof(T), .type = type, .value = {.i = scalar.to<T>()}};
  };
  switch (type) {
    case ScalarType::Double:
    case ScalarType::Float:
      return {.size = sizeof(float), .type = type, .value = {.f = scalar.to<float>()}};
    case ScalarType::Half:
      return {.size = sizeof(short), .type = type, .value = {.h = scalar.to<Half>()}};
    case ScalarType::BFloat16:
      return {.size = sizeof(short), .type = type, .value = {.bf16 = scalar.to<BFloat16>()}};
    case ScalarType::Float8_e4m3fn:
      return {.size = sizeof(Float8_e4m3fn), .type = type, .value = {.f8 = scalar.to<Float8_e4m3fn>()}};
    case ScalarType::Float8_e8m0fnu:
      return {.size = sizeof(Float8_e8m0fnu), .type = type, .value = {.f8e8m0 = scalar.to<Float8_e8m0fnu>()}};
    case ScalarType::ComplexHalf:
      return {.size = sizeof(int32_t), .type = type, .value = {.ch = scalar.to<c10::complex<Half>>()}};
    case ScalarType::ComplexFloat:
    case ScalarType::ComplexDouble:
      return {.size = sizeof(int64_t), .type = type, .value = {.cf = scalar.to<c10::complex<float>>()}};
    // UInt64 is the only integral type wide enough to need the unsigned union member.
    case ScalarType::UInt64:
      return {.size = sizeof(uint64_t), .type = type, .value = {.u = scalar.to<uint64_t>()}};
    case ScalarType::Long:
      return intScalar(int64_t{});
    case ScalarType::Int:
      return intScalar(int32_t{});
    case ScalarType::UInt32:
      return intScalar(uint32_t{});
    case ScalarType::Short:
      return intScalar(int16_t{});
    case ScalarType::UInt16:
      return intScalar(uint16_t{});
    case ScalarType::Char:
      return intScalar(int8_t{});
    case ScalarType::Byte:
      return intScalar(uint8_t{});
    case ScalarType::Bool:
      return intScalar(bool{});
    default:
      TORCH_INTERNAL_ASSERT(false, "Unsupported scalar type '", type, "' on MPS backend.");
  }
}

MPSScalar getMPSScalar(const TensorBase& cpu_scalar) {
  TORCH_CHECK(cpu_scalar.dim() == 0, "Passed CPU tensor to MPS op");
  const auto type = cpu_scalar.scalar_type();
  // Unlike getMPSScalar(Scalar), which checks the range like CPU does for Scalar arguments such as alpha, narrow the
  // way CPU casts a scalar operand to the common dtype: values out of float range round to inf or the largest float
  // instead of raising
  if (type == kDouble) [[unlikely]] {
    const auto value = c10::convert<float>(*cpu_scalar.const_data_ptr<double>());
    return {.size = sizeof(value), .type = type, .value = {.f = value}};
  }
  if (type == kComplexDouble) [[unlikely]] {
    const auto value = c10::convert<c10::complex<float>>(*cpu_scalar.const_data_ptr<c10::complex<double>>());
    return {.size = sizeof(value), .type = type, .value = {.cf = value}};
  }
  MPSScalar s{.size = static_cast<size_t>(cpu_scalar.element_size()), .type = type};
  TORCH_CHECK(s.size <= sizeof(s.value), "Unsupported CPU scalar type ", type);
  std::memcpy(&s.value, cpu_scalar.const_data_ptr(), s.size);
  return s;
}

MPSGraphTensorData* getMPSGraphTensorFromScalar(MPSStream* mpsStream, MPSScalar& scalar) {
  scalar.buffer = getIMPSAllocator()->allocScalarBufferWithValue(&scalar.value, scalar.size);
  return [[[MPSGraphTensorData alloc] initWithMTLBuffer:scalar.getMTLBuffer()
                                                  shape:@[ @1 ]
                                               dataType:getMPSScalarType(scalar.type)] autorelease];
}

void resize_tensor(Tensor* output) {
  output->resize_(output->sizes());
}

Tensor wrapped_scalar_tensor_mps(const Scalar& scalar, const Device device) {
  // Copied and modified from aten/stc/ATen/ScalarOps.h
  // as MPS doesn't support float64 tensor.
  Tensor tensor;
  if (scalar.isFloatingPoint()) {
    tensor = at::scalar_tensor(scalar, at::device(device).dtype(kFloat));
  } else if (scalar.isBoolean()) {
    tensor = at::scalar_tensor(scalar, at::device(device).dtype(at::kBool));
  } else if (scalar.isComplex()) {
    tensor = at::scalar_tensor(scalar, at::device(device).dtype(at::kComplexFloat));
  } else {
    TORCH_INTERNAL_ASSERT(scalar.isIntegral(false));
    tensor = at::scalar_tensor(scalar, at::device(device).dtype(at::kLong));
  }
  tensor.unsafeGetTensorImpl()->set_wrapped_number(true);
  return tensor;
}

MPSGraph* make_mps_graph() {
  MPSGraph* mpsGraph = [[MPSGraph new] autorelease];
  return mpsGraph;
}

MPSGraphTensor* mpsGraphUnrankedPlaceHolder(MPSGraph* mpsGraph, MPSDataType dataType) {
  return [mpsGraph placeholderWithShape:nil dataType:dataType name:nil];
}

MPSGraphTensor* mpsGraphRankedPlaceHolder(MPSGraph* mpsGraph, MPSDataType dataType, MPSShape* mpsShape) {
  return [mpsGraph placeholderWithShape:mpsShape dataType:dataType name:nil];
}

MPSGraphTensor* mpsGraphRankedPlaceHolder(MPSGraph* mpsGraph, const TensorBase& tensor) {
  return [mpsGraph placeholderWithShape:getMPSShape(tensor) dataType:getMPSScalarType(tensor) name:nil];
}

MPSGraphTensor* mpsGraphScalarPlaceHolder(MPSGraph* mpsGraph, MPSDataType dataType) {
  return [mpsGraph placeholderWithShape:@[ @1 ] dataType:dataType name:nil];
}

MPSGraphTensor* mpsGraphScalarPlaceHolder(MPSGraph* mpsGraph, const Scalar& scalar) {
  return [mpsGraph placeholderWithShape:@[ @1 ] dataType:getMPSScalarType(scalar.type()) name:nil];
}

// this is meant to suppress the availability warning on castTensor
// we pass ScalarType instead of MPSDataType to handle MPSDataTypeBoolean's availability too
MPSGraphTensor* castMPSTensor(MPSGraph* mpsGraph, MPSGraphTensor* tensor, MPSDataType toType) {
  if ([tensor dataType] == toType) {
    return tensor;
  }
  return [mpsGraph castTensor:tensor toType:toType name:@"castTensor"];
}

MPSGraphTensor* castMPSTensor(MPSGraph* mpsGraph, MPSGraphTensor* tensor, ScalarType toType) {
  return [mpsGraph castTensor:tensor toType:getMPSScalarType(toType) name:@"castTensor"];
}

MPSGraphTensor* convertNHWCtoNCHW(MPSGraph* mpsGraph, MPSGraphTensor* tensor) {
  TORCH_INTERNAL_ASSERT(tensor.shape.count == 4, "Tensor must have 4 dimensions!");
  return [mpsGraph transposeTensor:[mpsGraph transposeTensor:tensor dimension:3 withDimension:2 name:nil]
                         dimension:2
                     withDimension:1
                              name:nil];
}

std::string get_mem_format_string(c10::MemoryFormat memory_format) {
  std::string mem_format_key;
  switch (memory_format) {
    case at::MemoryFormat::Contiguous:
      mem_format_key = "Contiguous";
      break;
    case at::MemoryFormat::ChannelsLast:
      mem_format_key = "ChannelsLast";
      break;
    default:
      TORCH_CHECK(false, "Invalid memory format", memory_format);
  }

  return mem_format_key;
}

MPSGraphCache* MPSGraphCache::_instance_cache = nullptr;

MPSKernelCache* MPSKernelCache::_instance_cache = nullptr;

void MPSGraphCache::profileCachedGraph(const CacheEntry& cacheEntry) const {
  auto& profiler = getMPSProfiler();
  if (profiler.isOperationProfilingEnabled()) {
    std::string graphKey = cacheEntry.key_;
    // for interval-based signpost tracing, we begin the interval here to be able
    // to measure the time it takes to compile the graphs (if graph newly created),
    // and also the time potentially spent on gather/scatter of graph's input tensors
    profiler.beginProfileKernel(cacheEntry.cachedGraph_->graph(), graphKey, true, getCurrentMPSStream());
  }
}

class MPSGraphCacheCallback : public IMpsAllocatorCallback {
 public:
  MPSGraphCacheCallback() : graph_cache(MPSGraphCache::getInstance()) {}

  void executeMPSAllocatorCallback(void* ptr, EventType event) override {}

 private:
  MPSGraphCache* graph_cache;
};

REGISTER_MPS_ALLOCATOR_CALLBACK("mps_graph_cache_callback", MPSGraphCacheCallback);

// MetalShaderLibrary implementation

namespace {
// Guards `library` and the lazily populated caches of every MetalShaderLibrary.
// A file-static rather than a member keeps sizeof(MetalShaderLibrary) stable for
// out-of-tree extensions; every accessor that touches those members is defined
// in this file. Contention is irrelevant: these are one-time lazy-init paths.
std::mutex cache_mutex;
} // namespace

MetalShaderLibrary::~MetalShaderLibrary() {
  for (const auto& it : cplMap) {
    auto [cpl, func] = it.second;
    [cpl release];
    [func release];
  }
}

id<MTLLibrary> MetalShaderLibrary::getLibrary() {
  std::lock_guard guard(cache_mutex);
  if (!library) [[unlikely]] {
    TORCH_INTERNAL_ASSERT(nparams == 0);
    library = compileLibrary(shaderSource);
  }
  return library;
}

id<MTLLibrary> MetalShaderLibrary::getLibrary(const std::initializer_list<std::string>& params) {
  TORCH_INTERNAL_ASSERT(nparams == params.size());
  std::lock_guard guard(cache_mutex);
  std::string key;
  for (const auto& p : params) {
    key += ':';
    key += p;
  }
  auto found_lib = libMap.find(key);
  if (found_lib != libMap.end()) {
    return found_lib->second;
  }
  id<MTLLibrary> lib = nil;
  auto it = params.begin();
  switch (nparams) {
    case 1:
      lib = compileLibrary(fmt::format(fmt::runtime(shaderSource), *it));
      break;
    case 2: {
      auto& first = *it++;
      auto& second = *it;
      lib = compileLibrary(fmt::format(fmt::runtime(shaderSource), first, second));
      break;
    }
    case 3: {
      auto& first = *it++;
      auto& second = *it++;
      auto& third = *it;
      lib = compileLibrary(fmt::format(fmt::runtime(shaderSource), first, second, third));
      break;
    }
    default:
      TORCH_INTERNAL_ASSERT(false, "Unsupported number of parameters ", nparams);
  }
  return libMap.try_emplace(std::move(key), lib).first->second;
}

id<MTLLibrary> MetalShaderLibrary::compileLibrary(const std::string& src) {
  static auto fast_math = []() {
    auto const val = c10::utils::get_env("PYTORCH_MPS_FAST_MATH");
    return val.has_value() && val != "0";
  }();
  NSError* error = nil;
  MTLCompileOptions* options = compile_options;
  if (!options) {
    options = [[MTLCompileOptions new] autorelease];
    [options setLanguageVersion:static_cast<MTLLanguageVersion>(metal_language_version())];
    options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    options.mathFloatingPointFunctions =
        fast_math ? MTLMathFloatingPointFunctionsFast : MTLMathFloatingPointFunctionsPrecise;
  }

  const auto str = [NSString stringWithCString:src.c_str() encoding:NSASCIIStringEncoding];
  auto device = MPSDevice::getInstance()->device();
  library = [device newLibraryWithSource:str options:options error:&error];
  if (library == nil) {
    if ([error domain] == MTLLibraryErrorDomain && [error code] == MTLLibraryErrorCompileFailure) {
      TORCH_CHECK_WITH(SyntaxError, false, [[error localizedDescription] UTF8String]);
    }
    TORCH_CHECK(false, "Failed to create metal library, error: ", [[error description] UTF8String]);
  }
  return library;
}

std::pair<id<MTLComputePipelineState>, id<MTLFunction>> MetalShaderLibrary::getLibraryPipelineState(
    const std::string& fname,
    id<MTLLibrary> lib,
    c10::ArrayRef<MPSScalar> constants) {
  auto key = lib ? fmt::format("{}:{}", reinterpret_cast<void*>(lib), fname) : fname;
  for (const auto& constant : constants) {
    // Preserve the exact bits sent to Metal, including signed zeros and NaN payloads.
    uint64_t bits = 0;
    TORCH_INTERNAL_ASSERT(constant.size <= sizeof(bits));
    std::memcpy(&bits, &constant.value, constant.size);
    fmt::format_to(std::back_inserter(key), ":{}={:#x}", c10::toString(constant.type), bits);
  }
  {
    std::lock_guard guard(cache_mutex);
    auto found_cpl = cplMap.find(key);
    if (found_cpl != cplMap.end()) {
      return found_cpl->second;
    }
  }

  if (!lib) {
    lib = getLibraryForFunc(fname);
  }
  NSError* error = nil;
  auto name = [NSString stringWithUTF8String:fname.c_str()];
  id<MTLFunction> func = [lib newFunctionWithName:name];
  TORCH_CHECK(func, "Failed to create function state object for: ", constants.empty() ? fname : key);
  auto declarations = func.functionConstantsDictionary;
  // Only set constants reported by Metal, since the compiler may optimize
  // away some of the supplied constants (e.g. binary_scalar_buffer when
  // bool remainder is folded to zero).
  // If Metal reports no constants, supplied values still affect the cache
  // key, but specialization is skipped. Older dense kernels may then read
  // past the end of a scalar buffer.
  if (declarations.count) {
    [func autorelease];
    auto values = [[MTLFunctionConstantValues new] autorelease];
    for (MTLFunctionConstant* decl in declarations.allValues) {
      if (decl.index >= constants.size()) {
        TORCH_CHECK(!decl.required, fname, " missing function constant at index ", decl.index);
        continue;
      }
      const auto& constant = constants[decl.index];
      const auto type = scalarToMetalDataType(constant.type);
      TORCH_CHECK(decl.type == type, fname, " incorrect type for function constant at index ", decl.index);
      [values setConstantValue:&constant.value type:type atIndex:decl.index];
    }
    func = [lib newFunctionWithName:name constantValues:values error:&error];
    TORCH_CHECK(func, "Failed to specialize ", fname, ", error: ", [[error description] UTF8String]);
  }
  auto desc = [[MTLComputePipelineDescriptor new] autorelease];
  desc.computeFunction = func;
  desc.label = func.name;
  auto cpl = [[lib device] newComputePipelineStateWithDescriptor:desc options:0 reflection:nullptr error:&error];
  TORCH_CHECK(cpl, "Failed to created pipeline state object, error: ", [[error description] UTF8String]);

  std::lock_guard guard(cache_mutex);
  auto [it, inserted] = cplMap.try_emplace(std::move(key), cpl, func);
  if (!inserted) {
    [cpl release];
    [func release];
  }
  return it->second;
}

bool MetalShaderLibrary::hasFunction(const std::string& fname) {
  // Lazily build a set of all kernel names exposed by the library. The library is immutable post-load, so the set is
  // computed once per library instance. Used by exec_unary_kernel to decide whether to take the direct per-(in,out)
  // kernel or fall back to the `_dense_cast_` cast variant.
  {
    std::lock_guard guard(cache_mutex);
    if (functionNamesPopulated) [[likely]] {
      return functionNames.contains(fname);
    }
  }
  // getFunctionNames() takes the lock itself, so it has to run unlocked here.
  auto names = getFunctionNames();
  std::lock_guard guard(cache_mutex);
  if (!functionNamesPopulated) {
    functionNames.insert(names.begin(), names.end());
    functionNamesPopulated = true;
  }
  return functionNames.contains(fname);
}

std::vector<std::string> MetalShaderLibrary::getFunctionNames() {
  {
    std::lock_guard guard(cache_mutex);
    TORCH_CHECK(library || nparams == 0, "Library must be initialized first");
  }
  std::vector<std::string> rc;
  @autoreleasepool {
    NSArray<NSString*>* names = [getLibrary() functionNames];
    rc.reserve([names count]);
    for (auto idx : c10::irange([names count])) {
      rc.emplace_back([[names objectAtIndex:idx] UTF8String]);
    }
  }
  return rc;
}

std::shared_ptr<MetalKernelFunction> MetalShaderLibrary::getKernelFunction(const std::string& name) {
  auto [cpl, func] = getLibraryPipelineState(name);
  return std::make_shared<MetalKernelFunction>(cpl, func);
}

MetalKernelFunction* MetalShaderLibrary::getCachedKernelFunctionPtr(const std::string& name) {
  {
    std::lock_guard guard(cache_mutex);
    auto it = kernelCache.find(name);
    if (it != kernelCache.end()) {
      return it->second.get();
    }
  }

  // getLibraryPipelineState() takes the lock, so build the kernel before
  // reacquiring it. A racing thread may have cached `name` first, in which case
  // try_emplace keeps the winner and this one is dropped.
  auto [cpl, func] = getLibraryPipelineState(name);
  auto kernel = std::make_unique<MetalKernelFunction>(cpl, func);
  std::lock_guard guard(cache_mutex);
  return kernelCache.try_emplace(name, std::move(kernel)).first->second.get();
}

class BundledShaderLibrary : public MetalShaderLibrary {
 public:
  BundledShaderLibrary() : MetalShaderLibrary("") {}

  std::vector<std::string> getFunctionNames() override {
    auto rc = MetalShaderLibrary::getFunctionNames();
    std::erase_if(rc, [&](const auto& name) { return variantLibraries.contains(name); });
    for (const auto& it : variantLibraries) {
      rc.push_back(it.first);
    }
    return rc;
  }

 protected:
  id<MTLLibrary> getLibrary() override {
    std::lock_guard guard(cache_mutex);
    if (!library) [[unlikely]] {
      // Listed newest first: a kernel defined by several sections resolves to the first one
      const std::vector<std::pair<std::string, bool (*)()>> variantSections = {
#ifdef CAN_BUILD_METAL_41
          {"metal_41", has_metal_4_1},
#endif
#ifdef CAN_BUILD_METAL_4
          // kernels_40.metallib is built with -mmacos-version-min=26.2 (MPP
          // cooperative-tensor ABI); every kernel it defines shadows the
          // metal_basic one when has_mpp() holds.
          {"metal_40", has_mpp},
#endif
      };
      for (const auto& [section, isSupported] : variantSections) {
        if (!isSupported()) {
          continue;
        }
        auto lib = loadSection(section);
        @autoreleasepool {
          for (NSString* name in [lib functionNames]) {
            variantLibraries.try_emplace([name UTF8String], lib);
          }
        }
      }
      library = loadSection("metal_basic");
    }
    return library;
  }

  id<MTLLibrary> getLibrary(const std::initializer_list<std::string>& params) override {
    TORCH_CHECK(false, "Should never be called");
  }

  id<MTLLibrary> getLibraryForFunc(const std::string& fname) override {
    auto basicLibrary = getLibrary();
    auto it = variantLibraries.find(fname);
    return it != variantLibraries.end() ? it->second : basicLibrary;
  }

 private:
  static id<MTLLibrary> loadSection(const std::string& name) {
    NSError* error = nil;
    auto lib = [MPSDevice::getInstance()->device() newLibraryWithData:getSectionData(name) error:&error];
    TORCH_CHECK(lib, "Failed to create metal library, error: ", [[error description] UTF8String]);
    return lib;
  }

  static dispatch_data_t getSectionData(const std::string& name) {
    uint32_t idx = 0;
    for (const auto cnt : c10::irange(_dyld_image_count())) {
      if (strstr(_dyld_get_image_name(cnt), "/libtorch_cpu.dylib")) {
        idx = cnt;
        break;
      }
    }
    const auto* mach_header = reinterpret_cast<const struct mach_header_64*>(_dyld_get_image_header(idx));
    unsigned long mtl_lib_size = 0;
    const auto* mtl_lib_data = getsectiondata(mach_header, "__TEXT", name.c_str(), &mtl_lib_size);
    TORCH_CHECK(mtl_lib_data != nullptr, "Can't find metal library section ", name);
    return dispatch_data_create(mtl_lib_data,
                                mtl_lib_size,
                                dispatch_get_main_queue(),
                                ^(){
                                });
  }

  std::unordered_map<std::string, id<MTLLibrary>> variantLibraries;
};

// Inner extent below which the per-element strided kernel beats the ILP tile.
// Measured safe for both unary and binary, so a single shared value suffices.
static constexpr int64_t INNER_CONTIGUOUS_MIN_EXTENT = 16;

// True for a strided view whose innermost coalesced dim is unit-stride for every
// operand, which the inner_contiguous kernels exploit.
static bool isInnerContiguous(const TensorIteratorBase& iter) {
  return iter.ndim() >= 2 && !iter.is_contiguous() && iter.has_contiguous_first_dim();
}

// Binds outer sizes then each operand's outer strides in kernel buffer order,
// returning the next free buffer index for the caller's packed dims.
static unsigned bindInnerContiguousOuter(id<MTLComputeCommandEncoder> encoder,
                                         const TensorIteratorBase& iter,
                                         unsigned base,
                                         std::initializer_list<int> arg_order) {
  mtl_setBytes(encoder, iter.shape().slice(1), base);
  unsigned idx = base + 1;
  for (int arg : arg_order) {
    mtl_setBytes(encoder, iter.strides(arg).slice(1), idx++);
  }
  return idx;
}

void MetalShaderLibrary::exec_unary_kernel(TensorIteratorBase& iter,
                                           const std::string& name,
                                           std::optional<c10::Scalar> alpha,
                                           std::optional<c10::ScalarType> scalar_arg_type,
                                           std::optional<uint32_t> ilp_threshold) {
  // Decompose 64-bit tensor into 32-bit ones
  if (!iter.can_use_32bit_indexing()) {
    for (auto&& sub_iter : iter.with_32bit_indexing()) {
      exec_unary_kernel(sub_iter, name, alpha, scalar_arg_type, ilp_threshold);
    }
    return;
  }

  auto inputTensor = iter.input(0);
  auto outputTensor = iter.output(0);
  uint32_t length = iter.numel();
  if (length == 0) {
    return;
  }
  using namespace mps;
  // For contiguous non-alpha unary ops we have two kernel flavors: an
  // ILP_PER_THREAD-wide one that wins on large tensors, and a one-thread-per-
  // element scalar fallback for small tensors where the ILP per-thread
  // overhead isn't amortized. Crossover measured empirically on M-series.
  // Crossover empirically measured on M-series across {sin, cos, tanh, exp} x
  // {f32, f16, bf16}: cos/sin cross over near 128K, exp/tanh near 256K. Picking
  // 256K here avoids regressions on every measured op at the cost of leaving
  // some 128-256K wins on the table. Revisit per-Apple-GPU if wider data exists.
  constexpr uint32_t ILP_DISPATCH_THRESHOLD = 1u << 18; // 262144 elements
  const bool is_contiguous = iter.is_contiguous();
  // ILP is gated on floating-point output dtype. Integer outputs come only from
  // cheap ops (neg/abs/sqr/bitwise_not) where the smaller threadgroup count
  // from the wider per-thread tile regresses real-world sizes, and complex
  // outputs lose because the wide per-thread state spills out of registers.
  // Opt-in ILP for non-floating (bool/int) output if ilp_threshold_specified
  const bool ilp_eligible_dtype = c10::isFloatingType(outputTensor.scalar_type()) || ilp_threshold.has_value();
  bool dense_ilp = is_contiguous && !alpha.has_value() && ilp_eligible_dtype &&
      length >= ilp_threshold.value_or(ILP_DISPATCH_THRESHOLD);
  // Bench-only override (PYTORCH_UNARY_FORCE_FLAVOR): pin a flavor for A/B.
  const auto force_flavor = c10::utils::get_env("PYTORCH_UNARY_FORCE_FLAVOR");
  if (is_contiguous && !alpha.has_value() && force_flavor) {
    if (*force_flavor == "ilp")
      dense_ilp = true;
    else if (*force_flavor == "scalar")
      dense_ilp = false;
  }
  const auto alpha_type = scalar_arg_type.has_value() ? scalar_arg_type.value() : iter.common_dtype();
  // Prefer the ILP inner_contiguous kernel over the per-element strided one once
  // the contiguous inner run amortizes the per-run outer-offset calc.
  bool inner_contiguous = !is_contiguous && iter.shape()[0] >= INNER_CONTIGUOUS_MIN_EXTENT && isInnerContiguous(iter);
  if (!is_contiguous && force_flavor) {
    if (*force_flavor == "strided")
      inner_contiguous = false;
    else if (*force_flavor == "inner_contiguous")
      inner_contiguous = isInnerContiguous(iter);
  }
  // Same-dtype identity copy has no functor: move the inner run as raw bytes
  // (widest aligned vector) so a narrow-dtype copy isn't capped at the typed
  // sizeof(T)*ILP bytes/thread.
  const bool byte_copy =
      inner_contiguous && name == "copy_identity" && outputTensor.scalar_type() == inputTensor.scalar_type();
  // alpha kernels are registered under "_dense_" (unary_alpha_dense); only the
  // plain unary path has the new "_dense_scalar_" / "_dense_" (ILP) split.
  std::string_view dense_suffix;
  if (inner_contiguous) {
    dense_suffix = "inner_contiguous";
  } else if (!is_contiguous) {
    dense_suffix = "strided";
  } else if (dense_ilp || alpha.has_value()) {
    dense_suffix = "dense";
  } else {
    dense_suffix = "dense_scalar";
  }
  auto kernel_name = fmt::format("{}_{}_{}_{}{}",
                                 name,
                                 dense_suffix,
                                 scalarToMetalTypeString(outputTensor),
                                 scalarToMetalTypeString(inputTensor),
                                 alpha.has_value() ? fmt::format("_{}", scalarToMetalTypeString(alpha_type)) : "");
  // Castout-fallback path: if the direct per-(out,in) kernel isn't registered, swap to the `_dense_castout_<in>` /
  // `_strided_castout_<in>` variant. The castout kernel computes the functor in the input dtype and casts the result to
  // the user's output dtype on store (via store_at_offs), matching CPU's "compute in input precision, cast on store"
  // semantics. Castout variants don't exist for alpha kernels, so skip the fallback when alpha is set (existing
  // TORCH_CHECK still fires for missing direct kernel).
  bool cast_needed = false;
  bool cast_ilp = false;
  if (!alpha.has_value() && !hasFunction(kernel_name)) {
    cast_needed = true;
    // ILP castout is opt-in via caller-supplied ilp_threshold (mirrors exec_binary_kernel).
    // Default is off because for general unary ops the runtime ScalarType switch in
    // store_at_offs has variable cost. Copy-style call sites that know they're bandwidth-bound
    // can pass ilp_threshold=0u (or a custom crossover) to force ILP whenever the launch shape
    // and dtypes are compatible.
    cast_ilp = is_contiguous && ilp_threshold.has_value() && length >= ilp_threshold.value();
    if (cast_ilp) {
      dense_suffix = "dense_castout_ilp";
    } else if (inner_contiguous) {
      dense_suffix = "inner_contiguous_castout";
    } else {
      dense_suffix = is_contiguous ? "dense_castout" : "strided_castout";
    }
    dense_ilp = false;
    kernel_name = fmt::format("{}_{}_{}", name, dense_suffix, scalarToMetalTypeString(inputTensor));
  }
  // The byte-erased copy kernel is type-agnostic (one kernel, not per-dtype).
  if (byte_copy) {
    kernel_name = "inner_contiguous_copy";
  }
  @autoreleasepool {
    auto cplState = getPipelineStateForFunc(kernel_name);

    MPSStream* mpsStream = getCurrentMPSStream();
    dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
      auto computeEncoder = mpsStream->commandEncoder();

      getMPSProfiler().beginProfileKernel(cplState, name, {inputTensor}, mpsStream);

      [computeEncoder setComputePipelineState:cplState];
      bind_iter_tensors(computeEncoder, iter);
      // Strided kernels use a 2D dispatch (grid.x = innermost dim, grid.y = product of outer dims) so the kernel can
      // read pos[0] directly from thread_position_in_grid.x and skip one div/mod per element. shape()[0] is the
      // innermost dim after TensorIterator's reorder+coalesce.
      const auto dispatch_strided_2d = [&]() {
        const auto inner = static_cast<NSUInteger>(iter.shape()[0]);
        const auto outer = static_cast<NSUInteger>(length) / inner;
        mtl_dispatch2DJob(computeEncoder, cplState, inner, outer);
      };
      if (cast_needed) {
        // {dense,strided}_castout take the output dtype at runtime via the ScalarType in the trailing constant buffer;
        // input is read at compile-time Tin.
        const auto out_type = static_cast<uint32_t>(outputTensor.scalar_type());
        if (cast_ilp) {
          c10::metal::vec3<uint32_t> size_outtype_numel = {
              static_cast<uint32_t>(c10::elementSize(outputTensor.scalar_type())), out_type, length};
          mtl_setBytes(computeEncoder, size_outtype_numel, 2);
          mtl_dispatch1DJob(
              computeEncoder, cplState, (length + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD);
        } else if (is_contiguous) {
          std::array<uint32_t, 2> size_outtype = {static_cast<uint32_t>(c10::elementSize(outputTensor.scalar_type())),
                                                  out_type};
          mtl_setBytes(computeEncoder, size_outtype, 2);
          mtl_dispatch1DJob(computeEncoder, cplState, length);
        } else if (inner_contiguous) {
          const auto inner = static_cast<uint32_t>(iter.shape()[0]);
          const std::array<uint32_t, 4> packed = {static_cast<uint32_t>(iter.ndim() - 1),
                                                  inner,
                                                  static_cast<uint32_t>(c10::elementSize(outputTensor.scalar_type())),
                                                  out_type};
          mtl_setBytes(computeEncoder, packed, bindInnerContiguousOuter(computeEncoder, iter, 2, {1, 0}));
          const auto inner_tiles =
              (static_cast<NSUInteger>(inner) + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD;
          mtl_dispatch2DJob(computeEncoder, cplState, inner_tiles, static_cast<NSUInteger>(length) / inner);
        } else {
          std::array<uint32_t, 2> ndim_outtype = {static_cast<uint32_t>(iter.ndim()), out_type};
          mtl_setArgs<2>(computeEncoder, iter.shape(), iter.strides(1), iter.strides(0), ndim_outtype);
          dispatch_strided_2d();
        }
      } else if (dense_ilp) {
        mtl_setBytes(computeEncoder, length, 2);
        mtl_dispatch1DJob(
            computeEncoder, cplState, (length + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD);
      } else if (inner_contiguous) {
        const auto inner = static_cast<uint32_t>(iter.shape()[0]);
        const auto outer = static_cast<NSUInteger>(length) / inner;
        if (byte_copy) {
          const auto inner_bytes = inner * static_cast<uint32_t>(iter.element_size(0));
          const std::array<uint32_t, 2> packed = {static_cast<uint32_t>(iter.ndim() - 1), inner_bytes};
          mtl_setBytes(computeEncoder, packed, bindInnerContiguousOuter(computeEncoder, iter, 2, {1, 0}));
          mtl_dispatch2DJob(computeEncoder, cplState, (static_cast<NSUInteger>(inner_bytes) + 15) / 16, outer);
        } else {
          const std::array<uint32_t, 2> packed = {static_cast<uint32_t>(iter.ndim() - 1), inner};
          const auto packed_idx = bindInnerContiguousOuter(computeEncoder, iter, 2, {1, 0});
          mtl_setBytes(computeEncoder, packed, packed_idx);
          if (alpha) {
            mtl_setBytes(computeEncoder, getMPSScalar(*alpha, alpha_type), packed_idx + 1);
          }
          const auto inner_tiles =
              (static_cast<NSUInteger>(inner) + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD;
          mtl_dispatch2DJob(computeEncoder, cplState, inner_tiles, outer);
        }
      } else {
        if (!is_contiguous) {
          mtl_setArgs<2>(
              computeEncoder, iter.shape(), iter.strides(1), iter.strides(0), static_cast<uint32_t>(iter.ndim()));
        }
        if (alpha) {
          mtl_setBytes(computeEncoder, getMPSScalar(*alpha, alpha_type), is_contiguous ? 2 : 6);
        }
        if (!is_contiguous) {
          dispatch_strided_2d();
        } else {
          mtl_dispatch1DJob(computeEncoder, cplState, length);
        }
      }

      getMPSProfiler().endProfileKernel(cplState, mpsStream);
    });
  }
}

void MetalShaderLibrary::exec_unary_kernel_raw(std::string_view name,
                                               MTLBuffer_t src_buf,
                                               uint32_t src_offs_bytes,
                                               c10::ScalarType src_dtype,
                                               MTLBuffer_t dst_buf,
                                               uint32_t dst_offs_bytes,
                                               c10::ScalarType dst_dtype,
                                               uint32_t numel,
                                               std::optional<uint32_t> ilp_threshold) {
  if (numel == 0) {
    return;
  }
  const bool use_ilp = ilp_threshold.has_value() && numel >= ilp_threshold.value();
  const std::string_view suffix = use_ilp ? "dense_castout_ilp" : "dense_castout";
  const auto kernel_name = fmt::format("{}_{}_{}", name, suffix, scalarToMetalTypeString(src_dtype));
  @autoreleasepool {
    auto cplState = getPipelineStateForFunc(kernel_name);
    MPSStream* mpsStream = getCurrentMPSStream();
    dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
      auto computeEncoder = mpsStream->commandEncoder();
      getMPSProfiler().beginProfileKernel(cplState, kernel_name, /*isGraph=*/false, mpsStream);
      [computeEncoder setComputePipelineState:cplState];
      [computeEncoder setBuffer:dst_buf offset:dst_offs_bytes atIndex:0];
      [computeEncoder setBuffer:src_buf offset:src_offs_bytes atIndex:1];
      const auto out_type = static_cast<uint32_t>(dst_dtype);
      const auto elem_size = static_cast<uint32_t>(c10::elementSize(dst_dtype));
      if (use_ilp) {
        c10::metal::vec3<uint32_t> size_outtype_numel = {elem_size, out_type, numel};
        mtl_setBytes(computeEncoder, size_outtype_numel, 2);
        mtl_dispatch1DJob(
            computeEncoder, cplState, (numel + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD);
      } else {
        std::array<uint32_t, 2> size_outtype = {elem_size, out_type};
        mtl_setBytes(computeEncoder, size_outtype, 2);
        mtl_dispatch1DJob(computeEncoder, cplState, numel);
      }
      getMPSProfiler().endProfileKernel(cplState, mpsStream);
    });
  }
}

void MetalShaderLibrary::exec_binary_kernel(TensorIteratorBase& iter,
                                            const std::string& name,
                                            std::optional<c10::Scalar> alpha,
                                            std::optional<c10::ScalarType> scalar_arg_type,
                                            std::optional<c10::ScalarType> natural_output_dtype,
                                            std::optional<uint32_t> ilp_threshold) {
  // TODO: Figure a better place to downcast double scalars (probably in tensor iterator itself?)
  // Right now running something like 1.0-torch.rand(5, device='mps') will create iterator with
  // double as common dtype (because Python floating point are always 64-bit values)
  TORCH_CHECK(iter.output().scalar_type() != at::kDouble, "float64 is not supported on MPS");

  // Skip for empty iterators
  if (iter.numel() == 0) {
    return;
  }

  // Decompose 64-bit tensor into 32-bit ones
  if (!iter.can_use_32bit_indexing()) {
    for (auto&& sub_iter : iter.with_32bit_indexing()) {
      exec_binary_kernel(sub_iter, name, alpha, scalar_arg_type, natural_output_dtype, ilp_threshold);
    }
    return;
  }

  // Output-cast routing: when the user-facing output dtype diverges from the
  // kernel's natural output, force the strided `_castout_` kernel variant.
  // The default `natural` is `iter.dtype(0)` -- arithmetic kernels are
  // template-instantiated for whatever dtype the user requested, so there's
  // no divergence to handle. Comparison stubs declare `kBool` and
  // `polar`/`make_complex` declare `toComplexType(common)`, which lets the
  // dispatcher route through the new castout path when the user's `out=`
  // dtype diverges from that fixed natural output.
  const auto natural = natural_output_dtype.value_or(iter.output().scalar_type());
  const bool output_cast_needed = iter.output().scalar_type() != natural;

  auto convert_double_scalar = [](Tensor& t) {
    if (t.dim() != 0) {
      return;
    }
    if (t.scalar_type() == kDouble) {
      t = t.to(kFloat);
    } else if (t.scalar_type() == kComplexDouble) {
      t = t.to(kComplexFloat);
    }
  };

  Tensor input = iter.input(0);
  Tensor other = iter.input(1);
  Tensor out = iter.output();

  convert_double_scalar(input);
  convert_double_scalar(other);

  MPSStream* mpsStream = getCurrentMPSStream();
  bool cast_needed = input.scalar_type() != other.scalar_type();
  bool use_scalar_kernel = false;
  bool scalar_on_lhs = false;

  const bool input_is_full = input.numel() == out.numel();
  const bool other_is_full = other.numel() == out.numel();

  // The scalar specialization is skipped when the user-facing output dtype
  // differs from the kernel's natural output: only the strided castout
  // variant is registered for that combination.
  if (!output_cast_needed && out.is_contiguous()) {
    if (input.numel() == 1 && !input_is_full && other_is_full && other.is_contiguous()) {
      use_scalar_kernel = true;
      scalar_on_lhs = true;
    } else if (other.numel() == 1 && !other_is_full && input_is_full && input.is_contiguous()) {
      use_scalar_kernel = true;
      scalar_on_lhs = false;
    }
  }

  // Scalar fast-path: host-promote the scalar to the common dtype so we can
  // use the no-cast scalar kernel and skip the per-element runtime switch.
  // Only safe when (a) the tensor already matches the common dtype (else the
  // matching no-cast kernel doesn't exist) and (b) `.to(common)` is bit-exact.
  // Conservatively limited to int scalar with a float32-backed common (kFloat
  // or kComplexFloat) -- both are lossless on the host, and the GPU cast path
  // also widens via op_math_t=float, so the two paths produce identical
  // results. Half/bfloat (and complex-half) are skipped because narrowing an
  // int directly to half on host differs from the GPU widen-to-float-then-
  // narrow-on-store sequence for values that overflow half range.
  if (use_scalar_kernel && cast_needed) {
    const auto common = iter.common_dtype();
    const auto& tensor_dtype = scalar_on_lhs ? other.scalar_type() : input.scalar_type();
    const auto& scalar_dtype = scalar_on_lhs ? input.scalar_type() : other.scalar_type();
    const auto common_real = c10::isComplexType(common) ? c10::toRealValueType(common) : common;
    const bool safe_host_promote =
        tensor_dtype == common && c10::isIntegralType(scalar_dtype, /*includeBool=*/true) && common_real == kFloat;
    if (safe_host_promote) {
      if (scalar_on_lhs) {
        input = input.to(common);
      } else {
        other = other.to(common);
      }
      cast_needed = false;
    }
  }

  const auto alpha_type =
      scalar_arg_type.has_value() ? scalar_arg_type.value() : (cast_needed ? out.scalar_type() : iter.common_dtype());
  const auto alpha_suffix = alpha.has_value() ? fmt::format("_{}", scalarToMetalTypeString(alpha_type)) : "";

  // ILP variant mirrors the unary path: each thread processes ILP_PER_THREAD
  // elements. The kernel is applicable whenever the launch shape matches
  // binary_dense (contiguous, no cast / scalar / alpha); it is
  // registered for every dtype REGISTER_BINARY_OP touches. The crossover
  // (`ilp_threshold`) is owned by the caller: floating-point output defaults
  // to 256K (see exec_unary_kernel for the rationale), non-floating to
  // UINT32_MAX (i.e. off by default), and ops with a different
  // memory-bandwidth profile can override. PYTORCH_BINARY_FORCE_FLAVOR
  // overrides whenever the kernel is applicable, regardless of dtype.
  const bool ilp_applicable =
      !use_scalar_kernel && iter.is_contiguous() && !cast_needed && !alpha.has_value() && !output_cast_needed;
  const uint32_t threshold = ilp_threshold.value_or(
      c10::isFloatingType(out.scalar_type()) ? (1u << 18) : std::numeric_limits<uint32_t>::max());
  bool dense_ilp = ilp_applicable && static_cast<uint32_t>(iter.numel()) >= threshold;
  if (ilp_applicable) {
    if (auto force = c10::utils::get_env("PYTORCH_BINARY_FORCE_FLAVOR")) {
      if (force.value() == "ilp")
        dense_ilp = true;
      else if (force.value() == "scalar")
        dense_ilp = false;
    }
  }

  // Inner-contiguous: a strided iterator whose innermost (coalesced) dim is unit
  // stride for every operand, with no cast/scalar/alpha. Prefer the
  // ILP inner_contiguous kernel over the per-element strided one.
  const bool ic_applicable = !use_scalar_kernel && !cast_needed && !alpha.has_value() && !output_cast_needed &&
      !iter.is_contiguous() && isInnerContiguous(iter);
  bool inner_contiguous = ic_applicable && iter.shape()[0] >= INNER_CONTIGUOUS_MIN_EXTENT;
  if (ic_applicable) {
    if (auto force = c10::utils::get_env("PYTORCH_BINARY_FORCE_FLAVOR")) {
      if (force.value() == "strided")
        inner_contiguous = false;
      else if (force.value() == "inner_contiguous")
        inner_contiguous = true;
    }
  }

  // Both cast and non-cast variants use a `_{DTYPEO}_{DTYPEI}` suffix.
  // Conceptually the second suffix is the kernel's compute precision (= the
  // iterator's common dtype). For arithmetic ops out and common coincide in
  // every registered combo (DTYPEI=DTYPEO and inputs are promoted to common
  // before the kernel reads them, OPMATH variants widen further internally),
  // so we substitute out for the lookup. For comparison ops DTYPEO=bool but
  // DTYPEI varies with the read precision, so we use the actual common dtype.
  const auto cast_suffix_type =
      fmt::format("{}_{}",
                  scalarToMetalTypeString(out),
                  scalarToMetalTypeString(out.scalar_type() == kBool ? iter.common_dtype() : out.scalar_type()));
  const bool dense = !output_cast_needed && !dense_ilp && (iter.is_contiguous() || use_scalar_kernel);
  const int32_t scalar_buffer = use_scalar_kernel ? (scalar_on_lhs ? 1 : 2) : 0;
  std::string kernel_name;
  if (output_cast_needed) {
    // Force the strided castout path regardless of contiguity / scalar hints.
    // The strided binding code below also kicks in (see the
    // matching `output_cast_needed` short-circuit). Defensive: lookup fails
    // loudly via getPipelineStateForFunc if the op didn't register a
    // `_strided_castout_` variant (e.g. alpha or unusual functor combos).
    kernel_name = fmt::format("{}_strided_castout_{}_{}{}",
                              name,
                              scalarToMetalTypeString(natural),
                              scalarToMetalTypeString(iter.common_dtype()),
                              alpha_suffix);
  } else {
    // TODO: Implicitly pass both input and output types to non-cast kernels
    // The ILP suffix carries the unroll width (e.g. dense_ilp4) so future
    // variants (ilp8, ...) can coexist; see C10_METAL_ILP_PER_THREAD_STR.
    const auto suffix = dense ? "dense"
        : dense_ilp           ? "dense_ilp" C10_METAL_ILP_PER_THREAD_STR
        : inner_contiguous    ? "inner_contiguous"
                              : "strided";
    kernel_name = cast_needed ? fmt::format("{}_{}_cast_{}{}", name, suffix, cast_suffix_type, alpha_suffix)
                              : fmt::format("{}_{}_{}_{}{}",
                                            name,
                                            suffix,
                                            scalarToMetalTypeString(out),
                                            scalarToMetalTypeString(input),
                                            alpha_suffix);
  }
  dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
    @autoreleasepool {
      auto computeEncoder = mpsStream->commandEncoder();
      auto binaryPSO = use_scalar_kernel
          ? getPipelineStateForFuncWithConstants(kernel_name, {getMPSScalar(scalar_buffer, kInt)})
          : getPipelineStateForFunc(kernel_name);
      // this function call is a no-op if MPS Profiler is not enabled
      getMPSProfiler().beginProfileKernel(binaryPSO, kernel_name, {input, other}, mpsStream);
      [computeEncoder setComputePipelineState:binaryPSO];
      bind_iter_tensors(computeEncoder, iter);
      if (output_cast_needed) {
        // Strided castout path: shape/strides + (ndim, in_a_type, in_b_type,
        // out_type). The kernel reads inputs at runtime types and stores at
        // ndim_and_types.w (out dtype). This binding matches the
        // `binary_strided_castout` template at any contiguity/broadcast.
        std::array<int, 4> ndim_and_types = {iter.ndim(),
                                             static_cast<int>(input.scalar_type()),
                                             static_cast<int>(other.scalar_type()),
                                             static_cast<int>(out.scalar_type())};
        const auto sizes = dimDividers(iter.shape());
        mtl_setArgs<3>(computeEncoder, sizes, iter.strides(0), iter.strides(1), iter.strides(2), ndim_and_types);
      } else {
        if (dense || dense_ilp) {
          if (use_scalar_kernel) {
            // Rebind the scalar in case we promoted it above.
            mtl_setBuffer(computeEncoder, scalar_on_lhs ? input : other, scalar_buffer);
          }
          if (dense_ilp) {
            mtl_setBytes(computeEncoder, static_cast<uint32_t>(iter.numel()), 3);
          } else if (alpha) {
            mtl_setBytes(computeEncoder, getMPSScalar(*alpha, alpha_type), 3);
          }
          if (cast_needed) {
            std::array<int, 4> size_and_types = {static_cast<int>(c10::elementSize(input.scalar_type())),
                                                 static_cast<int>(c10::elementSize(other.scalar_type())),
                                                 static_cast<int>(input.scalar_type()),
                                                 static_cast<int>(other.scalar_type())};
            mtl_setBytes(computeEncoder, size_and_types, alpha ? 4 : 3);
          }
        } else if (inner_contiguous) {
          const auto inner = static_cast<uint32_t>(iter.shape()[0]);
          const std::array<uint32_t, 2> packed = {static_cast<uint32_t>(iter.ndim() - 1), inner};
          mtl_setBytes(computeEncoder, packed, bindInnerContiguousOuter(computeEncoder, iter, 3, {0, 1, 2}));
        } else {
          // Please note that shapes and strides of the iterator might be
          // different than that of its operands, for example binary op
          // between 4x4 tensor and scalar will result in 1D 16 element iterator
          std::array<int, 4> ndim_and_types = {iter.ndim(),
                                               static_cast<int>(input.scalar_type()),
                                               static_cast<int>(other.scalar_type()),
                                               static_cast<int>(out.scalar_type())};
          const auto sizes = dimDividers(iter.shape());
          if (alpha) {
            mtl_setArgs<3>(computeEncoder,
                           getMPSScalar(*alpha, alpha_type),
                           sizes,
                           iter.strides(0),
                           iter.strides(1),
                           iter.strides(2),
                           ndim_and_types);
          } else {
            mtl_setArgs<3>(computeEncoder, sizes, iter.strides(0), iter.strides(1), iter.strides(2), ndim_and_types);
          }
        }
      }
      if (inner_contiguous) {
        const auto inner = static_cast<uint32_t>(iter.shape()[0]);
        const auto inner_tiles =
            (static_cast<NSUInteger>(inner) + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD;
        mtl_dispatch2DJob(computeEncoder, binaryPSO, inner_tiles, static_cast<NSUInteger>(iter.numel()) / inner);
      } else {
        const auto dispatch_n =
            dense_ilp ? (iter.numel() + c10::metal::ILP_PER_THREAD - 1) / c10::metal::ILP_PER_THREAD : iter.numel();
        mtl_dispatch1DJob(computeEncoder, binaryPSO, dispatch_n);
      }
      getMPSProfiler().endProfileKernel(binaryPSO, mpsStream);
    }
  });
}

void MetalShaderLibrary::exec_ternary_kernel(TensorIteratorBase& iter,
                                             const std::string& name,
                                             std::optional<c10::Scalar> alpha,
                                             std::optional<c10::ScalarType> scalar_arg_type,
                                             std::optional<c10::Scalar> beta) {
  TORCH_INTERNAL_ASSERT(!beta || alpha, "beta requires alpha");
  // TODO: Figure a better place to downcast double scalars (probably in tensor iterator itself?)
  // Right now running something like 1.0-torch.rand(5, device='mps') will create iterator with
  // double as common dtype (because Python floating point are always 64-bit values)
  TORCH_CHECK(iter.output().scalar_type() != at::kDouble, "float64 is not supported on MPS");

  // Skip for empty iterators
  if (iter.numel() == 0) {
    return;
  }

  // Decompose 64-bit tensor into 32-bit ones. Must recurse into the ternary
  // exec: a binary dispatch here would look up nonexistent 2-input kernel
  // names for the 3-input op and fail at pipeline creation.
  if (!iter.can_use_32bit_indexing()) {
    for (auto&& sub_iter : iter.with_32bit_indexing()) {
      exec_ternary_kernel(sub_iter, name, alpha, scalar_arg_type, beta);
    }
    return;
  }

  auto convert_double_scalar = [](Tensor& t) {
    if (t.dim() != 0) {
      return;
    }
    if (t.scalar_type() == kDouble) {
      t = t.to(kFloat);
    } else if (t.scalar_type() == kComplexDouble) {
      t = t.to(kComplexFloat);
    }
  };

  Tensor input = iter.input(0);
  Tensor other1 = iter.input(1);
  Tensor other2 = iter.input(2);
  Tensor out = iter.output();

  convert_double_scalar(input);
  convert_double_scalar(other1);
  convert_double_scalar(other2);

  MPSStream* mpsStream = getCurrentMPSStream();
  // Cast kernels compute at the iterator's common dtype and load/store through
  // each buffer's own dtype, which is what the iterator's
  // promote_inputs_to_common_dtype/cast_common_dtype_to_outputs pair means on
  // a backend that does not materialize the temporaries.
  const auto compute_dtype = iter.maybe_common_dtype().value_or(out.scalar_type());
  const auto suffix = iter.is_contiguous() ? "dense" : "strided";
  const auto alpha_type = scalar_arg_type.value_or(compute_dtype);
  using namespace std::string_view_literals;
  const auto alpha_suffix =
      alpha.has_value() ? fmt::format("_{}{}", scalarToMetalTypeString(alpha_type), beta ? "_pair"sv : ""sv) : "";
  // TODO: Implicitly pass both input and output types to non-cast kernels
  const auto direct_name = fmt::format(
      "{}_{}_{}_{}{}", name, suffix, scalarToMetalTypeString(out), scalarToMetalTypeString(input), alpha_suffix);
  // Non-cast kernels are registered for other1/other2 matching the output, and
  // `input` either matching it too or, like `where`'s bool condition, having a
  // dedicated instantiation. Anything else, including an out= dtype differing
  // from the inputs, goes through the cast kernel.
  const auto cast_needed = other1.scalar_type() != out.scalar_type() || other2.scalar_type() != out.scalar_type() ||
      (input.scalar_type() != out.scalar_type() && !hasFunction(direct_name));
  const auto kernel_name = cast_needed
      ? fmt::format("{}_{}_cast_{}{}", name, suffix, scalarToMetalTypeString(compute_dtype), alpha_suffix)
      : direct_name;
  dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
    @autoreleasepool {
      auto computeEncoder = mpsStream->commandEncoder();
      auto binaryPSO = getPipelineStateForFunc(kernel_name);
      // this function call is a no-op if MPS Profiler is not enabled
      getMPSProfiler().beginProfileKernel(binaryPSO, kernel_name, {input, other1, other2}, mpsStream);
      [computeEncoder setComputePipelineState:binaryPSO];
      // Set input and output tensors
      bind_iter_tensors(computeEncoder, iter);
      // Alpha kernels bind the scalar right after the tensors, which pushes
      // everything that follows one slot down, so keep the index runtime
      unsigned idx = 4;
      if (alpha) {
        const auto a = getMPSScalar(*alpha, alpha_type);
        if (beta) {
          const auto b = getMPSScalar(*beta, alpha_type);
          std::array<uint8_t, 2 * sizeof(a.value)> params;
          std::memcpy(params.data(), &a.value, a.size);
          std::memcpy(params.data() + a.size, &b.value, b.size);
          mtl_setBytes(computeEncoder, c10::ArrayRef<uint8_t>(params.data(), a.size + b.size), idx++);
        } else {
          mtl_setBytes(computeEncoder, a, idx++);
        }
      }
      const std::array<int, 4> types = {static_cast<int>(input.scalar_type()),
                                        static_cast<int>(other1.scalar_type()),
                                        static_cast<int>(other2.scalar_type()),
                                        static_cast<int>(out.scalar_type())};
      // Iterator is contiguous if all of its elements are dense in storage,
      // i.e. it's true for both row-first and column-first tensors
      if (iter.is_contiguous()) {
        if (cast_needed) {
          const std::array<int, 4> sizes = {static_cast<int>(c10::elementSize(input.scalar_type())),
                                            static_cast<int>(c10::elementSize(other1.scalar_type())),
                                            static_cast<int>(c10::elementSize(other2.scalar_type())),
                                            static_cast<int>(c10::elementSize(out.scalar_type()))};
          mtl_setBytes(computeEncoder, sizes, idx++);
          mtl_setBytes(computeEncoder, types, idx++);
        }
      } else {
        // Please note that shapes and strides of the iterator might be
        // different than that of its operands, for example binary op
        // between 4x4 tensor and scalar will result in 1D 16 element iterator
        mtl_setBytes(computeEncoder, iter.shape(), idx++);
        for (const auto i : c10::irange(4)) {
          mtl_setBytes(computeEncoder, iter.strides(i), idx++);
        }
        mtl_setBytes(computeEncoder, iter.ndim(), idx++);
        mtl_setBytes(computeEncoder, types, idx++);
      }
      if (iter.is_contiguous()) {
        mtl_dispatch1DJob(computeEncoder, binaryPSO, iter.numel());
      } else {
        // Strided kernels take a 3D dispatch: the first three (coalesced) dims map straight onto the grid, so the
        // kernel reads their coordinates from thread_position_in_grid rather than dividing for them. Only dims past
        // the third pay for a div/mod, and TensorIterator has already coalesced whatever it could.
        const auto ndim = iter.ndim();
        const auto dim0 = static_cast<NSUInteger>(iter.shape()[0]);
        const auto dim1 = ndim > 1 ? static_cast<NSUInteger>(iter.shape()[1]) : 1;
        const auto dim2 = static_cast<NSUInteger>(iter.numel()) / (dim0 * dim1);
        bool transposed = false;
        for (const auto i : c10::irange(1, iter.ntensors())) {
          const auto strides = iter.strides(i);
          transposed |= ndim > 1 && strides[1] > 0 && strides[0] > strides[1];
        }
        if (transposed) {
          const auto tg_x = std::min<NSUInteger>(32, dim0);
          const auto tg_y = std::min({8UL, dim1, [binaryPSO maxTotalThreadsPerThreadgroup] / tg_x});
          [computeEncoder dispatchThreads:MTLSizeMake(dim0, dim1, dim2)
                    threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        } else {
          mtl_dispatch3DJob(computeEncoder, binaryPSO, dim0, dim1, dim2);
        }
      }
      getMPSProfiler().endProfileKernel(binaryPSO, mpsStream);
    }
  });
}

MetalShaderLibrary& MetalShaderLibrary::getBundledLibrary() {
  static BundledShaderLibrary l;
  return l;
}

// DynamicMetalShaderLibrary implementation
DynamicMetalShaderLibrary::~DynamicMetalShaderLibrary() {
  [library release];
}

// PrecompiledMetalShaderLibrary implementation
PrecompiledMetalShaderLibrary::PrecompiledMetalShaderLibrary(std::vector<uint8_t> data) : MetalShaderLibrary("") {
  auto device = MPSDevice::getInstance()->device();
  NSError* error = nil;
  dispatch_data_t dd =
      dispatch_data_create(data.data(), data.size(), dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  library = [device newLibraryWithData:dd error:&error];
  dispatch_release(dd);
  TORCH_CHECK(library, "Failed to load metallib: ", error ? [[error description] UTF8String] : "unknown error");
}

PrecompiledMetalShaderLibrary::PrecompiledMetalShaderLibrary(const std::string& path) : MetalShaderLibrary("") {
  auto device = MPSDevice::getInstance()->device();
  NSError* error = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
  library = [device newLibraryWithURL:url error:&error];
  TORCH_CHECK(library,
              "Failed to load metallib from '",
              path,
              "': ",
              error ? [[error description] UTF8String] : "unknown error");
}

PrecompiledMetalShaderLibrary::~PrecompiledMetalShaderLibrary() {
  [library release];
}

// MetalKernelFunction implementation
MetalKernelFunction::MetalKernelFunction(MTLComputePipelineState_t cps_, MTLFunction_t f_)
    : cps([cps_ retain]), func([f_ retain]) {}

MetalKernelFunction::~MetalKernelFunction() {
  [cps release];
  [func release];
}

void MetalKernelFunction::runCommandBlock(std::function<void(void)> run) {
  dispatch_sync_with_rethrow(getCurrentMPSStream()->queue(), ^() {
    @autoreleasepool {
      run();
    }
  });
}

void MetalKernelFunction::startEncoding() {
  encoder = getCurrentMPSStream()->commandEncoder();
  [encoder setComputePipelineState:cps];
}

void MetalKernelFunction::dispatch(uint64_t length, std::optional<uint64_t> group_size) {
  // thread_position_in_grid is at most 32-bit per axis; Metal silently truncates larger grids
  TORCH_CHECK_VALUE(length <= std::numeric_limits<uint32_t>::max(),
                    "Dispatch grid ",
                    length,
                    " exceeds 2^32 - 1 threads along one axis");
  if (length == 0) {
    return;
  }
  const auto max_tg_size = getMaxThreadsPerThreadgroup();
  const auto group_size_val = group_size.value_or(std::min(length, max_tg_size));
  TORCH_CHECK_VALUE(group_size_val <= max_tg_size, "Threadgroup size exceeds ", max_tg_size, " limit");
  [encoder dispatchThreads:MTLSizeMake(length, 1, 1) threadsPerThreadgroup:MTLSizeMake(group_size_val, 1, 1)];
}

void MetalKernelFunction::dispatch(c10::ArrayRef<uint64_t> length, c10::OptionalArrayRef<uint64_t> group_size) {
  TORCH_CHECK(!length.empty() && length.size() < 4, "Dispatch dimensions must be less than 3 and non-empty");
  TORCH_CHECK(!group_size.has_value() || group_size->size() == length.size(),
              "size and group_size must have same number of dimensions");
  if (length.size() == 1) {
    return dispatch(length[0], group_size.has_value() ? std::optional(group_size->at(0)) : std::nullopt);
  }
  // thread_position_in_grid is at most 32-bit per axis; Metal silently truncates larger grids
  TORCH_CHECK_VALUE(
      std::all_of(length.begin(), length.end(), [](auto dim) { return dim <= std::numeric_limits<uint32_t>::max(); }),
      "Dispatch grid ",
      c10::Join("x", length),
      " exceeds 2^32 - 1 threads along one axis");
  if (std::find(length.begin(), length.end(), 0) != length.end()) {
    return;
  }
  const auto dim = [](c10::ArrayRef<uint64_t> v, size_t i) -> NSUInteger { return i < v.size() ? v[i] : 1; };
  // A (max, 1, 1) threadgroup leaves a grid that is narrow along x on tiny threadgroups, so pack the outer axes
  if (!group_size.has_value()) {
    return mtl_dispatch3DJob(encoder, cps, length[0], dim(length, 1), dim(length, 2));
  }
  const auto max_tg_size = getMaxThreadsPerThreadgroup();
  auto tg_size = MTLSizeMake(group_size->at(0), dim(*group_size, 1), dim(*group_size, 2));
  TORCH_CHECK_VALUE(tg_size.width * tg_size.height * tg_size.depth <= max_tg_size,
                    "Threadgroup size exceeds ",
                    max_tg_size,
                    " limit");
  [encoder dispatchThreads:MTLSizeMake(length[0], dim(length, 1), dim(length, 2)) threadsPerThreadgroup:tg_size];
}

void MetalKernelFunction::setArg(unsigned idx, const at::TensorBase& t) {
  mtl_setBuffer(encoder, t, idx);
}

void MetalKernelFunction::setArg(unsigned idx, const void* ptr, uint64_t size) {
  TORCH_CHECK(size > 0);
  [encoder setBytes:ptr length:size atIndex:idx];
}

void MetalKernelFunction::setTensorListArg(unsigned idx, c10::ArrayRef<at::Tensor> tensors) {
  mtl_setTensorList(encoder, tensors, idx);
}

void MetalKernelFunction::setErrorBufferIndex(unsigned idx) {
  auto stream = ::at::mps::getCurrentMPSStream();
  [encoder setBuffer:stream->getErrorBuffer() offset:0 atIndex:idx];
}

uint64_t MetalKernelFunction::getMaxThreadsPerThreadgroup() const {
  return [cps maxTotalThreadsPerThreadgroup];
}

uint64_t MetalKernelFunction::getThreadExecutionWidth() const {
  return [cps threadExecutionWidth];
}

uint64_t MetalKernelFunction::getStaticThreadGroupMemoryLength() const {
  return [cps staticThreadgroupMemoryLength];
}

void* get_tensor_gpu_address(const at::TensorBase& t) {
  return reinterpret_cast<void*>(getMTLBufferStorage(t).gpuAddress + t.storage_offset() * t.element_size());
}

} // namespace at::native::mps

// Check that c10::metal::ScalarType is strict subset (with matching values) of c10::ScalarType
#define DTYPE_CHECKER(_n, _v, _t) \
  static_assert(static_cast<int>(::c10::ScalarType::_n) == static_cast<int>(::c10::metal::ScalarType::_n));
C10_METAL_ALL_TYPES_FUNCTOR(DTYPE_CHECKER)
