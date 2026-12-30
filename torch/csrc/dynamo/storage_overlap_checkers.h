#pragma once

#include <ATen/core/functional.h>
#include <c10/util/Exception.h>
#include <c10/util/SmallVector.h>
#include <c10/util/irange.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/dynamo/storage_overlap.h>
#include <torch/csrc/python_headers.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

namespace torch::dynamo {

/**
 * Class responsible for collecting and checking the storage overlap relations.
 *
 * The way GuardManager is implemented, when STORAGE_OVERLAPPING guard check is
 * run on a given tensor, we don't know if it is an overlapping or
 * non-overlapping tensor. There's no order to which GuardManager runs the guard
 * check so that we can split it in 2.
 *
 * Since we are only interested in the classification of each tensor (not
 * necessarily the order), we can just issue 2 STORAGE_OVERLAPPING guards
 * representing the overlapping tensors and the non-overlapping ones.
 *
 * In order to collect the information from both guards (so that we can call
 * `check_overlapping` function correctly), we need this class which stores
 * both kinds of tensors, and knows when it has collected each one of them.
 */
class StorageOverlapChecker {
 public:
  StorageOverlapChecker(
      size_t expected_overlapping,
      size_t expected_non_overlapping)
      : _expected_overlapping(expected_overlapping),
        _expected_non_overlapping(expected_non_overlapping) {}

  /**
   * Adds a tensor to the corresponding storage, based on whether it should be
   * an `overlapping` tensor or not.
   */
  void add(PyObject* obj, bool overlapping) {
    // Just check that `obj` is actually a tensor, so that we can keep it alive
    // by incrementing its ref-count.
    TORCH_CHECK(THPVariable_CheckExact(obj) || THPVariable_Check(obj));
    Py_INCREF(obj);
    _get(overlapping).push_back(obj);
  }

  void reset(bool overlapping) {
    auto& vec = _get(overlapping);
    for (auto item : vec) {
      Py_DECREF(item);
    }
    vec.clear();
  }

  /**
   * Maybe checks the storage overlapping relation.
   *
   * Before actually calling `check_overlapping` function, this function makes
   * sure it has collected all expected tensors.
   */
  bool maybe_check() {
    TORCH_CHECK(_expected_overlapping >= _overlapping.size());
    TORCH_CHECK(_expected_non_overlapping >= _non_overlapping.size());
    if (_expected_overlapping == _overlapping.size() &&
        _expected_non_overlapping == _non_overlapping.size()) {
      // Transform each list of PyObject* into an actual list of Tensors.
      auto overlapping_tensors = _tensors_from(_overlapping);
      auto non_overlapping_tensors = _tensors_from(_non_overlapping);
      return check_overlapping(overlapping_tensors, non_overlapping_tensors);
    } else {
      // If we haven't collected them all yet, keep on running.
      return true;
    }
  }

 private:
  /**
   * Returns a reference to the container that corresponds to the given
   * overlapping relation.
   */
  std::vector<PyObject*>& _get(bool overlapping) {
    return overlapping ? _overlapping : _non_overlapping;
  }

  /**
   * Transforms a given list of PyObject* into a list of Tensor.
   */
  std::vector<Tensor> _tensors_from(const std::vector<PyObject*>& objects) {
    return c10::fmap(
        objects, [](PyObject* obj) { return THPVariable_Unpack(obj); });
  }

  // Expected number of possibly overlapping tensors.
  size_t _expected_overlapping;
  // Expected number of non-overlapping tensors.
  size_t _expected_non_overlapping;
  // Collected possibly overlapping tensors.
  std::vector<PyObject*> _overlapping;
  // Collected non-overlapping tensors.
  std::vector<PyObject*> _non_overlapping;
};

struct TensorStorageRange {
  int64_t begin;
  int64_t end;
  size_t index;
};

constexpr size_t kMinStorageRangeSortSize = 9;

inline bool has_plain_static_metadata(const Tensor& tensor) {
  const auto* impl = tensor.unsafeGetTensorImpl();
  // Metadata access can dispatch to Python even with an exact TensorImpl.
  return typeid(*impl) == typeid(c10::TensorImpl) &&
      !impl->is_python_dispatch() && !impl->has_symbolic_sizes_strides();
}

template <typename GetTensor>
bool try_get_sorted_contiguous_ranges(
    size_t size,
    GetTensor get_tensor,
    c10::SmallVectorImpl<TensorStorageRange>& ranges) {
  ranges.clear();
  ranges.reserve(size);
  const auto dtype = get_tensor(0).dtype();
  for (const auto i : c10::irange(size)) {
    const auto& tensor = get_tensor(i);
    if (!has_plain_static_metadata(tensor) || tensor.dtype() != dtype ||
        !tensor.is_contiguous()) {
      return false;
    }
    const auto begin = tensor.storage_offset();
    const auto numel = tensor.numel();
    // The pairwise path handles repeated references to an empty tensor.
    if (numel == 0) {
      return false;
    }
    ranges.push_back({begin, begin + numel, i});
  }

  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    return a.begin < b.begin;
  });
  return true;
}

// The views share storage and have plain, concrete metadata. Return whether
// they are disjoint, or std::nullopt if the row-band check is inconclusive.
template <typename GetTensor>
std::optional<bool> try_check_disjoint_row_tiles(
    size_t size,
    GetTensor get_tensor) {
  const auto& first = get_tensor(0);
  if (first.dim() != 2) {
    return std::nullopt;
  }
  const auto row_stride = first.strides()[0];
  if (row_stride <= 0) {
    return std::nullopt;
  }
  const auto dtype = first.dtype();
  struct Tile {
    int64_t row;
    int64_t last_row;
    int64_t col;
    int64_t col_end;
  };
  c10::SmallVector<Tile, 16> tiles;
  tiles.reserve(size);
  for (const auto i : c10::irange(size)) {
    const auto& tensor = get_tensor(i);
    if (tensor.dim() != 2 || tensor.dtype() != dtype) {
      return std::nullopt;
    }
    const auto strides = tensor.strides();
    if (strides[0] != row_stride || strides[1] != 1) {
      return std::nullopt;
    }
    const auto sizes = tensor.sizes();
    const auto offset = tensor.storage_offset();
    const auto height = sizes[0];
    const auto width = sizes[1];
    // The pairwise path handles repeated references to an empty tensor.
    if (height == 0 || width == 0) {
      return std::nullopt;
    }
    const auto row = offset / row_stride;
    const auto col = offset % row_stride;
    if (width > row_stride - col) {
      return std::nullopt;
    }
    tiles.push_back({row, row + (height - 1), col, col + width});
  }
  std::sort(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) {
    return std::tie(a.row, a.col) < std::tie(b.row, b.col);
  });
  int64_t band_row = -1;
  int64_t last_row = -1;
  int64_t col_end = 0;
  for (const auto& tile : tiles) {
    if (tile.row != band_row) {
      if (tile.row <= last_row) {
        return std::nullopt;
      }
      band_row = tile.row;
    } else if (tile.col < col_end) {
      return false;
    }
    last_row = std::max(last_row, tile.last_row);
    col_end = tile.col_end;
  }
  return true;
}

class StorageOverlapPartitionChecker {
 public:
  StorageOverlapPartitionChecker(
      size_t expected_inputs,
      std::vector<std::vector<int64_t>> expected_partition,
      std::vector<std::vector<int64_t>> expected_storage_groups)
      : _expected_partition(std::move(expected_partition)),
        _expected_storage_groups(std::move(expected_storage_groups)),
        _inputs(expected_inputs, nullptr),
        _track_storages(
            _expected_partition.empty() &&
            expected_inputs >= kMinStorageRangeSortSize) {
    if (_track_storages) {
      _storages.resize(expected_inputs);
    }
  }

  void add(PyObject* obj, size_t input_index) {
    TORCH_CHECK(input_index < _inputs.size());
    TORCH_CHECK(_inputs[input_index] == nullptr);
    Py_INCREF(obj);
    _inputs[input_index] = obj;
    _seen++;
    if (_track_storages) {
      track_storage(obj, input_index);
    }
  }

  void reset(size_t input_index) {
    TORCH_CHECK(input_index < _inputs.size());
    if (_inputs[input_index] != nullptr) {
      Py_DECREF(_inputs[input_index]);
      _inputs[input_index] = nullptr;
      _seen--;
    }
  }

  bool maybe_check() {
    if (_seen < _inputs.size()) {
      return true;
    }

    if (!storage_groups_unchanged()) {
      return false;
    }

    if (_track_storages) {
      // Inputs on distinct storages can't overlap. Distinctness depends only
      // on the pointers, so skip the sort when they match the last distinct
      // set, as they do when the same tensors are passed every call.
      if (_storages == _distinct_storages) {
        return true;
      }
      if (std::find(_storages.begin(), _storages.end(), nullptr) ==
          _storages.end()) {
        auto sorted = _storages;
        std::sort(sorted.begin(), sorted.end(), std::less<>{});
        if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) {
          _distinct_storages = _storages;
          return true;
        }
      }
      if (auto disjoint = try_check_disjoint()) {
        return *disjoint;
      }
    }

    std::vector<Tensor> tensors;
    std::vector<int64_t> tensor_positions;
    tensors.reserve(_inputs.size());
    tensor_positions.reserve(_inputs.size());
    for (const auto i : c10::irange(_inputs.size())) {
      auto* obj = _inputs[i];
      TORCH_CHECK(obj != nullptr);
      if (THPVariable_CheckExact(obj) || THPVariable_Check(obj)) {
        tensors.push_back(THPVariable_Unpack(obj));
        tensor_positions.push_back(static_cast<int64_t>(i));
      }
    }

    auto partition = compute_overlapping_tensor_groups<StaticMeta>(tensors);
    for (auto& group : partition) {
      for (auto& index : group) {
        index = tensor_positions[index];
      }
    }
    return partition == _expected_partition;
  }

 private:
  // Runs while the input is still in cache from its other guards, so the
  // common case, all inputs on distinct storages, needs no pass over the
  // inputs at the end. Inputs the fast path can't handle record nullptr.
  void track_storage(PyObject* obj, size_t input_index) {
    const c10::StorageImpl* storage = nullptr;
    if (THPVariable_CheckExact(obj)) {
      const auto& tensor = THPVariable_Unpack(obj);
      if (has_plain_static_metadata(tensor)) {
        storage = tensor.unsafeGetTensorImpl()
                      ->unsafe_storage()
                      .unsafeGetStorageImpl();
      }
    }
    _storages[input_index] = storage;
  }

  std::optional<bool> try_check_disjoint() const {
    // Check all inputs before allocating scratch space. The generic type
    // check can invoke __class__, so leave it to the fallback.
    for (auto* obj : _inputs) {
      TORCH_CHECK(obj != nullptr);
      if (!THPVariable_CheckExact(obj)) {
        return std::nullopt;
      }
      const auto& tensor = THPVariable_Unpack(obj);
      if (!has_plain_static_metadata(tensor)) {
        return std::nullopt;
      }
      if (!tensor.unsafeGetTensorImpl()
               ->unsafe_storage()
               .unsafeGetStorageImpl()) {
        return std::nullopt;
      }
    }

    struct StorageInput {
      const c10::StorageImpl* storage;
      size_t index;
      const Tensor* tensor;
    };

    // The guard holds the Python owners until reset.
    std::vector<StorageInput> inputs;
    inputs.reserve(_inputs.size());
    for (const auto i : c10::irange(_inputs.size())) {
      const auto& tensor = THPVariable_Unpack(_inputs[i]);
      const auto* storage =
          tensor.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl();
      inputs.push_back({.storage = storage, .index = i, .tensor = &tensor});
    }
    // Keep the original pair order within each storage for the fallback.
    std::sort(inputs.begin(), inputs.end(), [](const auto& a, const auto& b) {
      return a.storage == b.storage
          ? a.index < b.index
          : std::less<const c10::StorageImpl*>{}(a.storage, b.storage);
    });

    // An empty partition only requires detecting the first overlapping pair.
    c10::SmallVector<TensorStorageRange, 16> ranges;
    for (size_t end = 0; end < inputs.size();) {
      const auto begin = end++;
      while (end < inputs.size() &&
             inputs[end].storage == inputs[begin].storage) {
        ++end;
      }
      const auto size = end - begin;
      if (size == 1) {
        continue;
      }
      const auto get_tensor = [&](size_t i) -> const Tensor& {
        return *inputs[begin + i].tensor;
      };
      if (size >= kMinStorageRangeSortSize) {
        if (try_get_sorted_contiguous_ranges(size, get_tensor, ranges)) {
          for (const auto i : c10::irange(1, size)) {
            if (ranges[i].begin < ranges[i - 1].end) {
              return false;
            }
          }
          continue;
        }
        if (auto disjoint = try_check_disjoint_row_tiles(size, get_tensor)) {
          if (!*disjoint) {
            return false;
          }
          continue;
        }
        // compute_overlapping_tensor_groups sweeps large buckets that the
        // fast paths can't prove disjoint.
        return std::nullopt;
      }

      for (const auto i : c10::irange(size)) {
        for (const auto j : c10::irange(i)) {
          if (!tensors_definitely_do_not_overlap<StaticMeta>(
                  get_tensor(i), get_tensor(j))) {
            return false;
          }
        }
      }
    }
    return true;
  }

  // AOTAutograd rebuilds the views of a storage from one synthetic base, so
  // inputs that shared a storage at compile time must still share one. A view
  // moved onto another storage changes the partition only if it overlaps
  // something there, which the partition check catches.
  bool storage_groups_unchanged() const {
    for (const auto& group : _expected_storage_groups) {
      const c10::StorageImpl* storage = nullptr;
      for (const auto k : c10::irange(group.size())) {
        auto* obj = _inputs[group[k]];
        if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
          return false;
        }
        const auto* impl = THPVariable_Unpack(obj)
                               .unsafeGetTensorImpl()
                               ->unsafe_storage()
                               .unsafeGetStorageImpl();
        if (k == 0) {
          storage = impl;
        } else if (impl != storage) {
          return false;
        }
      }
    }
    return true;
  }

  std::vector<std::vector<int64_t>> _expected_partition;
  std::vector<std::vector<int64_t>> _expected_storage_groups;
  std::vector<PyObject*> _inputs;
  size_t _seen{0};

  bool _track_storages;
  std::vector<const c10::StorageImpl*> _storages;
  std::vector<const c10::StorageImpl*> _distinct_storages;
};

} // namespace torch::dynamo
