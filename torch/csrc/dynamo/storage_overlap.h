#pragma once

#include <c10/util/ArrayRef.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/irange.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

// Finds out which tensors might overlap in memory. Everything is defined in
// this header, so that the checks can be inlined into the guards that run them
// on every call of a compiled frame.

namespace torch::dynamo {

/**
 * Dispatches metadata functions to the methods that return integer values,
 * i.e. used whenever static shapes are being used.
 *
 * These are used by the tensor storage overlapping check. Even though their
 * symbolic counterpart does work whenever static shapes are being used, the
 * introduced overhead might significantly worsen the performance.
 */
struct StaticMeta {
  static int64_t numel(const Tensor& t) {
    return t.numel();
  }

  static int64_t storage_offset(const Tensor& t) {
    return t.storage_offset();
  }

  static int64_t size(const Tensor& t, int64_t i) {
    return t.size(i);
  }

  static int64_t stride(const Tensor& t, int64_t i) {
    return t.stride(i);
  }
};

/**
 * Dispatches metadata functions to the methods that return c10::SymInt
 * values, i.e. used whenever dynamic shapes are being used.
 */
struct DynamicMeta {
  static SymInt numel(const Tensor& t) {
    return t.sym_numel();
  }

  static SymInt storage_offset(const Tensor& t) {
    return t.sym_storage_offset();
  }

  static SymInt size(const Tensor& t, int64_t i) {
    return t.sym_size(i);
  }

  static SymInt stride(const Tensor& t, int64_t i) {
    return t.sym_stride(i);
  }
};

// Offset of the last element of a non-empty tensor.
template <class Meta>
auto last_element_offset(const Tensor& t) {
  auto last = Meta::storage_offset(t);
  for (const auto i : c10::irange(t.dim())) {
    last += (Meta::size(t, i) - 1) * Meta::stride(t, i);
  }
  return last;
}

// Below this many tensors in one storage, checking all pairs is cheaper than
// sorting. It also keeps two-tensor callers (e.g. Inductor reinplacing) on the
// direct pairwise check. Exposed as overlap_sweep_min_bucket_size for tests.
constexpr size_t kSweepMinBucketSize = 8;

// Note [Disjoint element ranges never overlap]
// compute_overlapping_tensor_groups sweeps buckets of kSweepMinBucketSize or
// more tensors and skips pairs whose [storage_offset, last_element_offset]
// ranges are disjoint, so tensors_definitely_do_not_overlap must report no
// overlap for all such pairs. The contiguous shortcut satisfies this because
// storage_offset + numel == last_element_offset + 1 for a contiguous tensor.

/**
 * Assumption: x and y are known to share a storage, and we are trying to
 * determine if their memory is actually completely disjoint, based on
 * sizes/strides/storage_offset
 *
 * "Meta" should be one of the "*Meta" classes above. They dictate which
 * version of the metadata functions we should be using (symbolic vs.
 * concrete). Even though they have the same apparent behavior, the symbolic
 * version introduces a bit of overhead. Such an overhead might end up
 * becoming relevant if it's run enough times.
 *
 * See Note [Disjoint element ranges never overlap].
 */
template <class Meta>
bool tensors_definitely_do_not_overlap(const Tensor& x, const Tensor& y) {
  if (x.is_same(y)) {
    return false;
  }
  if (Meta::numel(x) == 0 || Meta::numel(y) == 0) {
    return true;
  }

  // Make x always on the left
  if (Meta::storage_offset(x) > Meta::storage_offset(y)) {
    return tensors_definitely_do_not_overlap<Meta>(y, x);
  }

  // Short-circuit in the "obvious" overlapping case: both tensors are
  // contiguous
  if (x.is_contiguous() && y.is_contiguous()) {
    if (Meta::storage_offset(x) + Meta::numel(x) > Meta::storage_offset(y)) {
      // definitely overlap
      return false;
    } else {
      // definitely no overlap
      return true;
    }
  }

  // Short-circuit: if last memory address of x is < start of y, then not
  // overlapping.
  if (last_element_offset<Meta>(x) < Meta::storage_offset(y)) {
    return true;
  }

  if (x.dim() == 2 && y.dim() == 2 && Meta::stride(x, 1) == 1 &&
      Meta::stride(y, 1) == 1) {
    // This cases is needed for the shampoo optimizer.
    // All tensors are 2d (non-contiguous), have the same outer stride, and have
    // an inner stride of 1 (so rows are contiguous)
    if (Meta::stride(x, 0) == Meta::stride(y, 0)) {
      auto offset_delta = Meta::storage_offset(y) - Meta::storage_offset(x);
      if (offset_delta < Meta::size(x, 1)) {
        // definitely overlaps (row 0 of y overlaps with row 0 of x)
        // Example:
        //   base = torch.arange(32).reshape(4, 8)
        //   x = base.narrow(1, 0, 4)
        //     x: size=(4, 4), stride=(8, 1), offset=0
        //   y = base.narrow(1, 3, 4)
        //     y: size=(4, 4), stride=(8, 1), offset=3
        return false;
      }
      auto x_total_elems_covered =
          Meta::stride(x, 0) * (Meta::size(x, 0) - 1) + Meta::size(x, 1);
      if (x_total_elems_covered <= offset_delta) {
        // definitely does not overlap (last byte of x is before start of y)
        // Example:
        //   x: size=(4, 4), stride=(8, 1), offset=0 (last byte is 27)
        //   y: size=(4, 4), stride=(8, 1), offset=28 (start byte is 28)
        return true;
      }
      // At this point, we want to check if the 0th row of y
      // overlaps with **some** row of x.
      // We can check this by shifting y backward by the shared stride,
      // repeatedly, until the first row of y is before the first row of x. Then
      // we can check if these rows overlap. We can accomplish this by modding
      // our offset by the stride.
      auto offset_delta_mod = offset_delta % Meta::stride(x, 0);
      // Example:
      // 0 1 2 3
      // 9 10 11 12
      // 18 19 20 21
      // 27 28 29 30
      //   x: size=(4, 4), stride=(9, 1), offset=0
      //   y: size=(4, 4), stride=(9, 1), offset=22 (this would not overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=23 (this would not overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=24 (this would overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=25 (this would overlap)
      // If the interval [modded_offset, modded_offset + x_size] falls entirely
      // without
      if (offset_delta_mod + Meta::size(y, 1) <= Meta::stride(x, 0)) {
        return true;
      }
    }
  }
  return false;
}

// Union-find over tensor indices, merging tensors that might overlap into
// connected components.
class OverlapComponents {
 public:
  explicit OverlapComponents(size_t n) : parents_(n) {
    std::iota(parents_.begin(), parents_.end(), 0);
  }

  int64_t find(int64_t i) {
    while (parents_[i] != i) {
      parents_[i] = parents_[parents_[i]];
      i = parents_[i];
    }
    return i;
  }

  void merge(int64_t i, int64_t j) {
    const auto root_i = find(i);
    const auto root_j = find(j);
    if (root_i != root_j) {
      parents_[root_j] = root_i;
    }
  }

  // The size of each index's component, indexed by root.
  std::vector<int64_t> sizes() {
    std::vector<int64_t> size(parents_.size(), 0);
    for (const auto i : c10::irange(parents_.size())) {
      size[find(static_cast<int64_t>(i))]++;
    }
    return size;
  }

 private:
  std::vector<int64_t> parents_;
};

/**
 * For every pair of tensors in `bucket` that might overlap, merges them in
 * `components`.
 *
 * `bucket` lists indices into `tensors`, in ascending order, of tensors that
 * share one storage.
 *
 * Small buckets (fewer than kSweepMinBucketSize tensors) check every pair.
 * Larger buckets sort the tensors by first element and sweep, running the
 * pairwise check only on pairs whose [first, last] element ranges intersect.
 * Pairs with disjoint ranges can't overlap (see Note [Disjoint element ranges
 * never overlap]), so the result is the same as checking every pair.
 *
 * Under DynamicMeta, if shape guards aren't suppressed, the sweep installs
 * different guards than checking every pair would: it compares element ranges
 * and skips disjoint pairs and pairs already in one group. Like the pairwise
 * check, it only asks whether a later tensor's offset is greater than an
 * earlier one's, so it never forces two offsets to be equal.
 */
template <class Meta>
void merge_overlapping_bucket(
    const std::vector<Tensor>& tensors,
    c10::ArrayRef<int64_t> bucket,
    OverlapComponents& components) {
  // The pairwise check is called with the later tensor first.
  const auto merge_if_overlapping = [&](int64_t later, int64_t earlier) {
    if (!tensors_definitely_do_not_overlap<Meta>(
            tensors[later], tensors[earlier])) {
      components.merge(later, earlier);
    }
  };

  if (bucket.size() < kSweepMinBucketSize) {
    for (const auto a : c10::irange(bucket.size())) {
      for (const auto b : c10::irange(a)) {
        merge_if_overlapping(bucket[a], bucket[b]);
      }
    }
    return;
  }

  // Mark repeated copies of the same tensor as overlapping and build a list of
  // distinct candidates. Copies are merged without reading their metadata,
  // which a sparse or unbacked tensor may not have usable.
  ska::flat_hash_map<c10::TensorImpl*, int64_t> first_copy;
  first_copy.reserve(bucket.size());
  std::vector<int64_t> candidates;
  for (const auto i : bucket) {
    const auto [it, inserted] =
        first_copy.emplace(tensors[i].unsafeGetTensorImpl(), i);
    if (inserted) {
      candidates.push_back(i);
    } else {
      components.merge(i, it->second);
    }
  }
  // Read numel only with two distinct tensors, and offsets only with two
  // non-empty ones. An unbacked numel can't be compared with 0, which the
  // pairwise check also hits with two distinct tensors. Once that's fixed
  // (https://github.com/pytorch/pytorch/issues/206650), the first
  // `candidates.size() >= 2` condition can go.
  if (candidates.size() >= 2) {
    std::erase_if(
        candidates, [&](int64_t i) { return Meta::numel(tensors[i]) == 0; });
  }
  if (candidates.size() < 2) {
    return;
  }

  using Offset = decltype(Meta::storage_offset(std::declval<const Tensor&>()));
  struct Range {
    Offset first;
    Offset last;
    int64_t index;
  };
  std::vector<Range> ranges;
  ranges.reserve(candidates.size());
  for (const auto i : candidates) {
    const auto& t = tensors[i];
    auto first = Meta::storage_offset(t);
    // For a contiguous tensor, use numel like the pairwise check's contiguous
    // shortcut does, which reads no strides.
    auto last = t.is_contiguous() ? first + Meta::numel(t) - 1
                                  : last_element_offset<Meta>(t);
    ranges.push_back({std::move(first), std::move(last), i});
  }

  // Sort by first element, ties by descending index. Like the pairwise check,
  // only ask whether the later tensor's offset is greater, and never compare
  // last elements, so no tie-break guard is added.
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
    if (a.index == b.index) {
      return false;
    }
    return a.index < b.index ? bool(b.first > a.first)
                             : !bool(a.first > b.first);
  });
  std::vector<const Range*> active;
  for (const auto& range : ranges) {
    std::erase_if(
        active, [&](const Range* other) { return other->last < range.first; });
    for (const auto* other : active) {
      // A pair already in one group can't change the partition.
      if (components.find(range.index) != components.find(other->index)) {
        merge_if_overlapping(
            std::max(range.index, other->index),
            std::min(range.index, other->index));
      }
    }
    active.push_back(&range);
  }
}

/**
 * Computes connected groups of tensors that might overlap.
 *
 * Tensors are first bucketed by storage, and tensors on different storages
 * are never reported as overlapping. Tensors without a storage (e.g. sparse)
 * share one bucket. Within each bucket, overlapping tensors are merged into
 * connected components (see merge_overlapping_bucket).
 *
 * So, for example, if tensor 1 overlaps with tensor 2, and tensor 3 with
 * tensor 4, the output contains the groups [1, 2] and [3, 4].
 *
 * The output is canonical, so partitions can be compared with ==: singletons
 * are omitted, each group is ascending, and groups are ordered by their
 * smallest index.
 */
template <class Meta>
std::vector<std::vector<int64_t>> compute_overlapping_tensor_groups(
    const std::vector<Tensor>& tensors) {
  const auto n = static_cast<int64_t>(tensors.size());

  // Bucket by storage: sorting by (StorageImpl*, index) makes each bucket a
  // contiguous, ascending run, which avoids a hash map and a vector allocation
  // per storage. Buckets are visited in order of their smallest index, so that
  // with DynamicMeta the guards installed don't depend on heap addresses.
  std::vector<std::pair<c10::StorageImpl*, int64_t>> by_storage;
  by_storage.reserve(n);
  for (const auto i : c10::irange(n)) {
    by_storage.emplace_back(
        tensors[i]
            .unsafeGetTensorImpl()
            ->unsafe_storage()
            .unsafeGetStorageImpl(),
        i);
  }
  std::sort(by_storage.begin(), by_storage.end());
  std::vector<int64_t> order;
  order.reserve(n);
  std::vector<std::pair<int64_t, int64_t>> buckets;
  for (const auto pos : c10::irange(n)) {
    order.push_back(by_storage[pos].second);
    if (pos == 0 || by_storage[pos].first != by_storage[pos - 1].first) {
      if (!buckets.empty()) {
        buckets.back().second = pos;
      }
      buckets.emplace_back(pos, n);
    }
  }
  std::sort(buckets.begin(), buckets.end(), [&](const auto& a, const auto& b) {
    return order[a.first] < order[b.first];
  });

  OverlapComponents components(n);
  for (const auto& [begin, end] : buckets) {
    merge_overlapping_bucket<Meta>(
        tensors,
        c10::ArrayRef<int64_t>(order).slice(begin, end - begin),
        components);
  }

  // Visiting tensors in index order keeps each group sorted and orders the
  // groups by their smallest index.
  const auto component_size = components.sizes();
  std::vector<std::vector<int64_t>> overlapping_groups;
  std::vector<int64_t> group_of_root(n, -1);
  for (const auto i : c10::irange(n)) {
    const auto root = components.find(i);
    if (component_size[root] < 2) {
      continue;
    }
    if (group_of_root[root] == -1) {
      group_of_root[root] = static_cast<int64_t>(overlapping_groups.size());
      overlapping_groups.emplace_back().reserve(component_size[root]);
    }
    overlapping_groups[group_of_root[root]].push_back(i);
  }
  return overlapping_groups;
}

// The indices of the tensors that might overlap some other tensor: the union
// of compute_overlapping_tensor_groups.
template <class Meta>
std::unordered_set<int64_t> compute_overlapping_tensors(
    const std::vector<Tensor>& tensors) {
  std::unordered_set<int64_t> aliased_tensor_indices;
  for (const auto& group : compute_overlapping_tensor_groups<Meta>(tensors)) {
    aliased_tensor_indices.insert(group.begin(), group.end());
  }
  return aliased_tensor_indices;
}

/**
 * Checks whether the storage overlapping relation is preserved.
 *
 * At this point, `non_overlapping` represents the tensors that should not
 * have overlapping storages. Similarly, `overlapping` represents the tensors
 * that should have overlapping storage in some way (or that we can't be sure).
 * All of them shared one storage at compile time and must still share one.
 *
 * This function checks whether the assumption above is true or not.
 */
inline bool check_overlapping(
    const std::vector<Tensor>& overlapping,
    const std::vector<Tensor>& non_overlapping) {
  // Merge the tensor lists.
  std::vector<Tensor> tensors;
  tensors.reserve(overlapping.size() + non_overlapping.size());
  tensors.insert(tensors.end(), overlapping.begin(), overlapping.end());
  tensors.insert(tensors.end(), non_overlapping.begin(), non_overlapping.end());
  // With overlapping inputs, AOTAutograd's merge_view_inputs rebuilds all of
  // them, overlapping or not, from one synthetic base. Without, the graph
  // treats them as independent, which a tensor moved onto another group's
  // storage might not be. Either way they must still share a storage.
  if (!tensors.empty()) {
    const auto* storage = tensors[0]
                              .unsafeGetTensorImpl()
                              ->unsafe_storage()
                              .unsafeGetStorageImpl();
    for (const auto& t : tensors) {
      if (t.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl() !=
          storage) {
        return false;
      }
    }
  }
  // This runs on every call of the compiled frame, so with one storage known,
  // merge the single bucket directly instead of building groups.
  std::vector<int64_t> bucket(tensors.size());
  std::iota(bucket.begin(), bucket.end(), 0);
  OverlapComponents components(tensors.size());
  merge_overlapping_bucket<StaticMeta>(tensors, bucket, components);
  // The `overlapping` tensors, which come first, must each overlap some other
  // tensor, and the rest none.
  const auto component_size = components.sizes();
  for (const auto i : c10::irange(tensors.size())) {
    const bool overlaps =
        component_size[components.find(static_cast<int64_t>(i))] > 1;
    if (overlaps != (i < overlapping.size())) {
      return false;
    }
  }
  return true;
}

} // namespace torch::dynamo
