// Merge-sort kernels for MPS. Two paths:
//   Path 1 - single-block: one threadgroup per row, used when the segment
//            fits in threadgroup memory.
//   Path 2 - multi-block:  segment split into ELEMS_PER_TG-sized blocks,
//            each block sorted independently, then log2(n_blocks) passes
//            of pairwise merges. Used when sort_size exceeds what one
//            threadgroup can hold, or when single-block would dispatch
//            too few TGs to keep the GPU busy.
//
// File layout:
//   1. Shared comparators & padding   (sort_compare, sort_init)
//   2. Merge primitives               (merge_partition, merge_step)
//   3. SIMD bitonic building blocks   (sort_shuffle_xor, bitonic_cas_lane,
//                                      simd_bitonic_sort4)
//   4. Block merge sort               (block_merge_sort)
//   5. Path 1 - single-block kernel   (sort_block)
//   6. Path 2 - multi-block kernels   (mb_sort_block, mb_merge)
//
// Included from Sort.metal - no top-level includes / `using` here so the
// includer controls them. SortRadix.h depends on sort_init/sort_compare
// declared here, so include this first.
#pragma once

// -----------------------------------------------------------------------------
// 1. Shared comparators & padding
// -----------------------------------------------------------------------------

template <typename T>
inline bool sort_compare(T a, T b, bool desc) {
  return desc ? c10::metal::less(b, a) : c10::metal::less(a, b);
}

// Returns true iff the element on the high wire (hi_v, hi_i) should move before
// the element on the low wire (lo_v, lo_i) in a strictly ascending comparator.
//
// For STABLE=false, every comparator in Symmetric XOR bitonic sort is strictly
// ascending (low wire < high wire) and strict less-than never swaps equal keys.
// Since padding slots start in [size, ELEMS_PER_TG) with the sort-order
// extremum sort_init<T>(desc) and sort_compare(init, x, desc) is always false,
// padding slots can never move to a lower index, so no index tie-break is
// needed to keep out-of-range padding indices out of [0, size).
template <bool STABLE, typename T, typename IdxT, ::metal::enable_if_t<!STABLE, bool> = true>
inline bool bitonic_should_swap(T lo_v, IdxT /*lo_i*/, T hi_v, IdxT /*hi_i*/, bool desc) {
  return sort_compare(hi_v, lo_v, desc);
}

template <bool STABLE,
          typename T,
          typename IdxT,
          ::metal::enable_if_t<STABLE && !::metal::is_floating_point_v<T>, bool> = true>
inline bool bitonic_should_swap(T lo_v, IdxT lo_i, T hi_v, IdxT hi_i, bool desc) {
  if (hi_v == lo_v) {
    return hi_i < lo_i;
  }
  return desc ? (lo_v < hi_v) : (hi_v < lo_v);
}

template <bool STABLE,
          typename T,
          typename IdxT,
          ::metal::enable_if_t<STABLE&& ::metal::is_floating_point_v<T>, bool> = true>
inline bool bitonic_should_swap(T lo_v, IdxT lo_i, T hi_v, IdxT hi_i, bool desc) {
  const bool lo_nan = (lo_v != lo_v);
  const bool hi_nan = (hi_v != hi_v);
  if (lo_nan || hi_nan) {
    if (lo_nan != hi_nan) {
      return desc ? hi_nan : lo_nan;
    }
    return hi_i < lo_i;
  }
  if (hi_v == lo_v) {
    return hi_i < lo_i;
  }
  return desc ? (lo_v < hi_v) : (hi_v < lo_v);
}

// Padding value for out-of-range slots. Chosen to sort to the end of the
// output (largest for asc, smallest for desc) so padding never lands among
// real data. Floats use NaN on asc because c10::metal::less puts NaNs last.
template <typename T, ::metal::enable_if_t<::metal::is_same_v<T, bool>, bool> = true>
inline T sort_init(bool desc) {
  return !desc;
}

template <typename T,
          ::metal::enable_if_t<!::metal::is_same_v<T, bool> && ::metal::is_floating_point_v<T>, bool> = true>
inline T sort_init(bool desc) {
  return desc ? T(-INFINITY) : T(NAN);
}

template <typename T,
          ::metal::enable_if_t<!::metal::is_same_v<T, bool> && !::metal::is_floating_point_v<T>, bool> = true>
inline T sort_init(bool desc) {
  return desc ? metal::numeric_limits<T>::lowest() : metal::numeric_limits<T>::max();
}

// -----------------------------------------------------------------------------
// 2. Merge primitives
//
// merge_partition finds the split point on the merge-path diagonal for two
// sorted runs; merge_step sequentially merges TN elements from that split.
// -----------------------------------------------------------------------------

template <typename Ptr>
inline int merge_partition(Ptr A, Ptr B, int a_sz, int b_sz, int diag, bool desc) {
  int lo = max(0, diag - b_sz), hi = min(diag, a_sz);
  while (lo < hi) {
    int m = lo + (hi - lo) / 2;
    if (sort_compare(B[diag - 1 - m], A[m], desc)) {
      hi = m;
    } else {
      lo = m + 1;
    }
  }
  return hi;
}

template <typename T, typename IdxT, short N>
inline void merge_step(const threadgroup T* A,
                       const threadgroup T* B,
                       const threadgroup IdxT* Ai,
                       const threadgroup IdxT* Bi,
                       int a_sz,
                       int b_sz,
                       thread T (&v)[N],
                       thread IdxT (&idx)[N],
                       bool desc) {
  T init = sort_init<T>(desc);
  int a = 0, b = 0;
  for (int i = 0; i < N; ++i) {
    T va = (a < a_sz) ? A[a] : init;
    T vb = (b < b_sz) ? B[b] : init;
    bool tb = (b < b_sz) && (a >= a_sz || sort_compare(vb, va, desc));
    v[i] = tb ? vb : va;
    idx[i] = tb ? Bi[b] : ((a < a_sz) ? Ai[a] : IdxT(0));
    b += int(tb);
    a += int(!tb);
  }
}

// -----------------------------------------------------------------------------
// 3. SIMD bitonic building blocks
//
// simd_bitonic_sort4 sorts TN=4 elements per lane across a full SIMD group
// (128 elements) as the first stage of block_merge_sort. The substages within
// a lane use register swaps. substages across lanes use simd_shuffle_xor.
// -----------------------------------------------------------------------------

template <typename T, ::metal::enable_if_t<::metal::is_same_v<T, bool>, bool> = true>
inline T sort_shuffle_xor(T v, ushort delta) {
  return bool(simd_shuffle_xor(uint(v), delta));
}

template <typename T, ::metal::enable_if_t<sizeof(T) == 1 && !::metal::is_same_v<T, bool>, bool> = true>
inline T sort_shuffle_xor(T v, ushort delta) {
  uchar u = as_type<uchar>(v);
  return as_type<T>(uchar(simd_shuffle_xor(uint(u), delta)));
}

template <typename T, ::metal::enable_if_t<sizeof(T) == 2, bool> = true>
inline T sort_shuffle_xor(T v, ushort delta) {
  ushort u = as_type<ushort>(v);
  return as_type<T>(ushort(simd_shuffle_xor(uint(u), delta)));
}

template <typename T, ::metal::enable_if_t<sizeof(T) == 4, bool> = true>
inline T sort_shuffle_xor(T v, ushort delta) {
  return simd_shuffle_xor(v, delta);
}

template <typename T, ::metal::enable_if_t<sizeof(T) == 8, bool> = true>
inline T sort_shuffle_xor(T v, ushort delta) {
  ulong u = as_type<ulong>(v);
  uint lo = simd_shuffle_xor(uint(u), delta);
  uint hi = simd_shuffle_xor(uint(u >> 32), delta);
  return as_type<T>(ulong(lo) | (ulong(hi) << 32));
}

// Order-preserving bijection between narrow integer types (<= 2 bytes) and
// ushort so (key, ushort idx) packs into a single 32-bit uint for bitonic sort.
template <typename T, ::metal::enable_if_t<::metal::is_same_v<T, bool>, bool> = true>
inline ushort to_order_key16(T v, bool desc) {
  return ushort(v) ^ ushort(desc ? 1u : 0u);
}

template <typename T, ::metal::enable_if_t<::metal::is_same_v<T, bool>, bool> = true>
inline T from_order_key16(ushort k, bool desc) {
  return bool(k ^ ushort(desc ? 1u : 0u));
}

template <typename T,
          ::metal::enable_if_t<!::metal::is_floating_point_v<T> && !::metal::is_same_v<T, bool> && sizeof(T) <= 2,
                               bool> = true>
inline ushort to_order_key16(T v, bool desc) {
  using U = ::metal::conditional_t<sizeof(T) == 1, uchar, ushort>;
  constexpr U sign_bit = U(1u << (sizeof(T) * 8 - 1));
  U u = as_type<U>(v);
  if (::metal::is_signed_v<T>) {
    u ^= sign_bit;
  }
  if (desc) {
    u = U(~u);
  }
  return ushort(u);
}

template <typename T,
          ::metal::enable_if_t<!::metal::is_floating_point_v<T> && !::metal::is_same_v<T, bool> && sizeof(T) <= 2,
                               bool> = true>
inline T from_order_key16(ushort k, bool desc) {
  using U = ::metal::conditional_t<sizeof(T) == 1, uchar, ushort>;
  constexpr U sign_bit = U(1u << (sizeof(T) * 8 - 1));
  U u = U(k);
  if (desc) {
    u = U(~u);
  }
  if (::metal::is_signed_v<T>) {
    u ^= sign_bit;
  }
  return as_type<T>(u);
}

inline void cas_packed32_local(thread uint& a, thread uint& b) {
  const uint lo = ::metal::min(a, b);
  const uint hi = ::metal::max(a, b);
  a = lo;
  b = hi;
}

template <ushort LANE_MASK>
inline void cas_packed32_lane(thread uint (&kv)[4], bool is_low) {
#pragma unroll
  for (short i = 0; i < 4; ++i) {
    const uint a = kv[i];
    const uint b = simd_shuffle_xor(a, LANE_MASK);
    kv[i] = is_low ? ::metal::min(a, b) : ::metal::max(a, b);
  }
}

inline void cond_reverse4_u32(thread uint (&kv)[4], bool rev) {
  if (rev) {
    uint t = kv[0];
    kv[0] = kv[3];
    kv[3] = t;
    t = kv[1];
    kv[1] = kv[2];
    kv[2] = t;
  }
}

inline void local_merge4_packed32(thread uint (&kv)[4]) {
  cas_packed32_local(kv[0], kv[2]);
  cas_packed32_local(kv[1], kv[3]);
  cas_packed32_local(kv[0], kv[1]);
  cas_packed32_local(kv[2], kv[3]);
}

template <ushort LANE_OFF, ::metal::enable_if_t<(LANE_OFF == 0), bool> = true>
inline void symxor_packed32_submerge(thread uint (& /*kv*/)[4], uint /*lane*/) {}

template <ushort LANE_OFF, ::metal::enable_if_t<(LANE_OFF > 0), bool> = true>
inline void symxor_packed32_submerge(thread uint (&kv)[4], uint lane) {
  cas_packed32_lane<LANE_OFF>(kv, (lane & uint(LANE_OFF)) == 0);
  symxor_packed32_submerge<LANE_OFF / 2>(kv, lane);
}

template <ushort LANE_K>
inline void symxor_packed32_stage(thread uint (&kv)[4], uint lane) {
  constexpr ushort HALF_K = LANE_K / 2;
  const bool is_low = (lane & uint(HALF_K)) == 0;
  cond_reverse4_u32(kv, !is_low);
  cas_packed32_lane<ushort(LANE_K - 1)>(kv, is_low);
  cond_reverse4_u32(kv, !is_low);
  symxor_packed32_submerge<HALF_K / 2>(kv, lane);
  local_merge4_packed32(kv);
}

// Fast path for <= 2-byte integer types (including keyed half/bfloat) with
// ushort indices: pack (order_key16(v) << 16) | idx into a single uint32.
// Halves simd_shuffle_xor ops and turns every comparator into hardware
// umin/umax; automatically stable and padding-safe because padding's extremum
// key paired with sentinel idx ~ushort(0) strictly exceeds every real pair.
template <typename T,
          typename IdxT,
          bool STABLE,
          ::metal::enable_if_t<!::metal::is_floating_point_v<T> && sizeof(T) <= 2 && sizeof(IdxT) == 2, bool> = true>
inline void simd_bitonic_sort4(thread T (&v)[4], thread IdxT (&idx)[4], uint lane, bool desc) {
  static_assert(!::metal::is_signed_v<IdxT>, "IdxT must be unsigned");
  uint kv[4];
#pragma unroll
  for (short i = 0; i < 4; ++i) {
    kv[i] = (uint(to_order_key16(v[i], desc)) << 16) | uint(idx[i]);
  }

  // Optimal 5-comparator in-register ascending sort.
  cas_packed32_local(kv[0], kv[1]);
  cas_packed32_local(kv[2], kv[3]);
  cas_packed32_local(kv[0], kv[2]);
  cas_packed32_local(kv[1], kv[3]);
  cas_packed32_local(kv[1], kv[2]);

  symxor_packed32_stage<2>(kv, lane);
  symxor_packed32_stage<4>(kv, lane);
  symxor_packed32_stage<8>(kv, lane);
  symxor_packed32_stage<16>(kv, lane);
  symxor_packed32_stage<32>(kv, lane);

#pragma unroll
  for (short i = 0; i < 4; ++i) {
    v[i] = from_order_key16<T>(ushort(kv[i] >> 16), desc);
    idx[i] = IdxT(kv[i] & 0xFFFFu);
  }
}

template <typename T, typename IdxT, bool STABLE>
inline void bitonic_cas_local(thread T& lo_v, thread IdxT& lo_i, thread T& hi_v, thread IdxT& hi_i, bool desc) {
  const bool do_swap = bitonic_should_swap<STABLE>(lo_v, lo_i, hi_v, hi_i, desc);
  const T tv = lo_v;
  lo_v = do_swap ? hi_v : lo_v;
  hi_v = do_swap ? tv : hi_v;
  const IdxT ti = lo_i;
  lo_i = do_swap ? hi_i : lo_i;
  hi_i = do_swap ? ti : hi_i;
}

template <typename T, typename IdxT, bool STABLE>
inline void bitonic_local_sort4(thread T (&v)[4], thread IdxT (&idx)[4], bool desc) {
  // Optimal 5-comparator in-register ascending sort.
  bitonic_cas_local<T, IdxT, STABLE>(v[0], idx[0], v[1], idx[1], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[2], idx[2], v[3], idx[3], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[0], idx[0], v[2], idx[2], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[1], idx[1], v[3], idx[3], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[1], idx[1], v[2], idx[2], desc);
}

template <typename T, typename IdxT, bool STABLE>
inline void bitonic_local_merge4(thread T (&v)[4], thread IdxT (&idx)[4], bool desc) {
  bitonic_cas_local<T, IdxT, STABLE>(v[0], idx[0], v[2], idx[2], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[1], idx[1], v[3], idx[3], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[0], idx[0], v[1], idx[1], desc);
  bitonic_cas_local<T, IdxT, STABLE>(v[2], idx[2], v[3], idx[3], desc);
}

template <typename T, typename IdxT>
inline void cond_reverse4(thread T (&v)[4], thread IdxT (&idx)[4], bool rev) {
  if (rev) {
    T tv = v[0];
    v[0] = v[3];
    v[3] = tv;
    tv = v[1];
    v[1] = v[2];
    v[2] = tv;
    IdxT ti = idx[0];
    idx[0] = idx[3];
    idx[3] = ti;
    ti = idx[1];
    idx[1] = idx[2];
    idx[2] = ti;
  }
}

// General cross-lane CAS: pack 4 ushort indices into 2 uint32 shuffles when
// sizeof(IdxT) == 2 to halve index shuffle instructions.
template <typename T, typename IdxT, bool STABLE, ::metal::enable_if_t<sizeof(IdxT) == 2, bool> = true>
inline void bitonic_cas_lane(thread T (&v)[4], thread IdxT (&idx)[4], bool is_low, ushort lane_mask, bool desc) {
  static_assert(!::metal::is_signed_v<IdxT>, "IdxT must be unsigned");
  const uint ip01 = simd_shuffle_xor(uint(idx[0]) | (uint(idx[1]) << 16), lane_mask);
  const uint ip23 = simd_shuffle_xor(uint(idx[2]) | (uint(idx[3]) << 16), lane_mask);
  const IdxT ip[4] = {IdxT(ip01), IdxT(ip01 >> 16), IdxT(ip23), IdxT(ip23 >> 16)};
#pragma unroll
  for (short i = 0; i < 4; ++i) {
    const T vi = v[i];
    const IdxT ii = idx[i];
    const T vp = sort_shuffle_xor(vi, lane_mask);
    const bool take = is_low ? bitonic_should_swap<STABLE>(vi, ii, vp, ip[i], desc)
                             : bitonic_should_swap<STABLE>(vp, ip[i], vi, ii, desc);
    v[i] = take ? vp : vi;
    idx[i] = take ? ip[i] : ii;
  }
}

template <typename T, typename IdxT, bool STABLE, ::metal::enable_if_t<sizeof(IdxT) != 2, bool> = true>
inline void bitonic_cas_lane(thread T (&v)[4], thread IdxT (&idx)[4], bool is_low, ushort lane_mask, bool desc) {
#pragma unroll
  for (short i = 0; i < 4; ++i) {
    const T vi = v[i];
    const IdxT ii = idx[i];
    const T vp = sort_shuffle_xor(vi, lane_mask);
    const IdxT ip = sort_shuffle_xor(ii, lane_mask);
    const bool take =
        is_low ? bitonic_should_swap<STABLE>(vi, ii, vp, ip, desc) : bitonic_should_swap<STABLE>(vp, ip, vi, ii, desc);
    v[i] = take ? vp : vi;
    idx[i] = take ? ip : ii;
  }
}

template <typename T, typename IdxT, ushort LANE_OFF, bool STABLE, ::metal::enable_if_t<(LANE_OFF == 0), bool> = true>
inline void symxor_gen_submerge(thread T (& /*v*/)[4], thread IdxT (& /*idx*/)[4], uint /*lane*/, bool /*desc*/) {}

template <typename T, typename IdxT, ushort LANE_OFF, bool STABLE, ::metal::enable_if_t<(LANE_OFF > 0), bool> = true>
inline void symxor_gen_submerge(thread T (&v)[4], thread IdxT (&idx)[4], uint lane, bool desc) {
  bitonic_cas_lane<T, IdxT, STABLE>(v, idx, (lane & uint(LANE_OFF)) == 0, LANE_OFF, desc);
  symxor_gen_submerge<T, IdxT, LANE_OFF / 2, STABLE>(v, idx, lane, desc);
}

template <typename T, typename IdxT, ushort LANE_K, bool STABLE>
inline void symxor_gen_stage(thread T (&v)[4], thread IdxT (&idx)[4], uint lane, bool desc) {
  constexpr ushort HALF_K = LANE_K / 2;
  const bool is_low = (lane & uint(HALF_K)) == 0;
  cond_reverse4(v, idx, !is_low);
  bitonic_cas_lane<T, IdxT, STABLE>(v, idx, is_low, ushort(LANE_K - 1), desc);
  cond_reverse4(v, idx, !is_low);
  symxor_gen_submerge<T, IdxT, HALF_K / 2, STABLE>(v, idx, lane, desc);
  bitonic_local_merge4<T, IdxT, STABLE>(v, idx, desc);
}

// Unrolled SymXOR for 32-bit keys: keeps maxTotalThreadsPerThreadgroup == 1024
// for both ushort and uint indices while giving constant shuffle masks.
template <typename T,
          typename IdxT,
          bool STABLE,
          ::metal::enable_if_t<sizeof(T) == 4 && sizeof(IdxT) <= 4, bool> = true>
inline void simd_bitonic_sort4(thread T (&v)[4], thread IdxT (&idx)[4], uint lane, bool desc) {
  bitonic_local_sort4<T, IdxT, STABLE>(v, idx, desc);

  symxor_gen_stage<T, IdxT, 2, STABLE>(v, idx, lane, desc);
  symxor_gen_stage<T, IdxT, 4, STABLE>(v, idx, lane, desc);
  symxor_gen_stage<T, IdxT, 8, STABLE>(v, idx, lane, desc);
  symxor_gen_stage<T, IdxT, 16, STABLE>(v, idx, lane, desc);
  symxor_gen_stage<T, IdxT, 32, STABLE>(v, idx, lane, desc);
}

// Loop-rolled SymXOR fallback for 64-bit keys and narrow keys with uint32
// indices: bounds register pressure so maxTotalThreadsPerThreadgroup stays 1024
// across all TPTG=1024 instantiations (e.g. mb_sort_block_bfloat_tptg1024).
template <typename T,
          typename IdxT,
          bool STABLE,
          ::metal::enable_if_t<!(!::metal::is_floating_point_v<T> && sizeof(T) <= 2 && sizeof(IdxT) == 2) &&
                                   !(sizeof(T) == 4 && sizeof(IdxT) <= 4),
                               bool> = true>
inline void simd_bitonic_sort4(thread T (&v)[4], thread IdxT (&idx)[4], uint lane, bool desc) {
  bitonic_local_sort4<T, IdxT, STABLE>(v, idx, desc);

  for (ushort lane_k = 2; lane_k <= 32; lane_k <<= 1) {
    const ushort half_k = lane_k >> 1;
    const bool is_low = (lane & uint(half_k)) == 0;
    cond_reverse4(v, idx, !is_low);
    bitonic_cas_lane<T, IdxT, STABLE>(v, idx, is_low, ushort(lane_k - 1), desc);
    cond_reverse4(v, idx, !is_low);
    for (ushort lo = half_k >> 1; lo >= 1; lo >>= 1) {
      bitonic_cas_lane<T, IdxT, STABLE>(v, idx, (lane & uint(lo)) == 0, lo, desc);
    }
    bitonic_local_merge4<T, IdxT, STABLE>(v, idx, desc);
  }
}

// -----------------------------------------------------------------------------
// 4. Block merge sort
//
// Sorts ELEMS_PER_TG = TPTG*TN elements held in threadgroup memory (tv/ti).
// First stage is a SIMD bitonic sort per 128-element SIMD group; subsequent
// stages double the merged run size up to TPTG.
// -----------------------------------------------------------------------------

template <typename T, typename IdxT, short TPTG, short TN, bool STABLE>
inline void block_merge_sort(threadgroup T* tv, threadgroup IdxT* ti, uint lid, bool desc) {
  static_assert(TN == 4 && TPTG >= 32, "block_merge_sort requires TN==4 and TPTG>=32");
  int base = lid * TN;
  thread T lv[TN];
  thread IdxT li[TN];
  for (int i = 0; i < TN; ++i) {
    lv[i] = tv[base + i];
    li[i] = ti[base + i];
  }

  simd_bitonic_sort4<T, IdxT, STABLE>(lv, li, lid & 31u, desc);

  if (TPTG >= 64) {
    constexpr int mt_first = 64;
    for (int i = 0; i < TN; ++i) {
      tv[base + i] = lv[i];
      ti[base + i] = li[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int grp = lid / mt_first, lane = lid % mt_first;
    int sz = TN * mt_first, st = sz * grp;
    int hsz = sz / 2;
    int diag = TN * lane;
    int p = merge_partition(tv + st, tv + st + hsz, hsz, hsz, diag, desc);
    merge_step<T, IdxT, TN>(tv + st + p,
                            tv + st + hsz + diag - p,
                            ti + st + p,
                            ti + st + hsz + diag - p,
                            hsz - p,
                            hsz - diag + p,
                            lv,
                            li,
                            desc);
  }
  for (int mt = 128; mt <= TPTG; mt *= 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < TN; ++i) {
      tv[base + i] = lv[i];
      ti[base + i] = li[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int grp = lid / mt, lane = lid % mt;
    int sz = TN * mt, st = sz * grp;
    int hsz = sz / 2;
    int diag = TN * lane;
    int p = merge_partition(tv + st, tv + st + hsz, hsz, hsz, diag, desc);
    merge_step<T, IdxT, TN>(tv + st + p,
                            tv + st + hsz + diag - p,
                            ti + st + p,
                            ti + st + hsz + diag - p,
                            hsz - p,
                            hsz - diag + p,
                            lv,
                            li,
                            desc);
  }
  if (TPTG >= 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < TN; ++i) {
    tv[base + i] = lv[i];
    ti[base + i] = li[i];
  }
}

// =============================================================================
// 5. Path 1 - single-block sort kernel
//
// One threadgroup per row. The whole segment is loaded into threadgroup
// memory, sorted in place with block_merge_sort and written out. Selected
// by the host when size <= TPTG*TN for the largest available TPTG.
// =============================================================================
template <typename T, short TPTG, short TN, bool STABLE>
inline void sort_block_body(const device T* inp,
                            threadgroup T* tgv,
                            threadgroup ushort* tgi,
                            int size,
                            long stride_sort,
                            long stride_seg,
                            bool desc,
                            uint tid_y,
                            uint lid) {
  constexpr int ELEMS_PER_TG = TPTG * TN;
  static_assert(ELEMS_PER_TG <= 65534, "ushort index requires ELEMS_PER_TG <= 65534");
  T init = sort_init<T>(desc);
  long base_in = long(tid_y) * stride_seg;
  for (int i = int(lid); i < ELEMS_PER_TG; i += TPTG) {
    tgv[i] = i < size ? inp[base_in + i * stride_sort] : init;
    // Out-of-range slots get sentinel ~0 (largest index) so padding sorts last
    // and its bogus index never leaks out.
    tgi[i] = i < size ? ushort(i) : ~ushort(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  block_merge_sort<T, ushort, TPTG, TN, STABLE>(tgv, tgi, lid, desc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T>
struct float_key_bits {
  using type = uint;
};
template <>
struct float_key_bits<half> {
  using type = ushort;
};
template <>
struct float_key_bits<bfloat> {
  using type = ushort;
};

template <typename T>
inline typename float_key_bits<T>::type to_stable_float_key(T val, bool desc, thread bool& is_neg_zero) {
  using U = typename float_key_bits<T>::type;
  constexpr uint nbits = sizeof(T) * 8;
  constexpr uint key_mask = uint(U(~U(0)));
  constexpr uint sign_bit = 1u << (nbits - 1);
  // val != val is NaN check; metal::isnan is buggy at large TGs on M2.
  // NaN bit payloads are canonicalized to quiet NaN on decode, matching
  // existing sort_block_fkey / from_radix_key behavior.
  if (val != val) {
    is_neg_zero = false;
    return U(desc ? 0u : key_mask);
  }
  uint bits = uint(as_type<U>(val));
  // Canonicalize -0.0 to +0.0 so -0.0 and +0.0 compare equal (preserving
  // original relative order on ties) while recording the sign bit separately.
  is_neg_zero = (bits == sign_bit);
  if (is_neg_zero) {
    bits = 0u;
  }
  uint is_neg = bits >> (nbits - 1);
  uint mask = (uint(0) - is_neg) | sign_bit;
  uint result = (bits ^ mask) & key_mask;
  if (desc) {
    result = (~result) & key_mask;
  }
  return U(result);
}

template <typename T>
inline T from_stable_float_key(typename float_key_bits<T>::type key, bool desc, bool is_neg_zero) {
  using U = typename float_key_bits<T>::type;
  constexpr uint nbits = sizeof(T) * 8;
  constexpr U sign_bit = U(1u << (nbits - 1));
  if (is_neg_zero) {
    return as_type<T>(sign_bit);
  }
  U r = desc ? U(~key) : key;
  U mask = (r & sign_bit) ? sign_bit : U(~U(0));
  return as_type<T>(U(r ^ mask));
}

template <typename T,
          short TPTG,
          short TN,
          bool STABLE,
          ::metal::enable_if_t<STABLE&& ::metal::is_floating_point_v<T>, bool> = true>
inline void sort_block_impl(const device T* inp,
                            threadgroup typename float_key_bits<T>::type* tgv,
                            threadgroup ushort* tgi,
                            device T* out_vals,
                            device long* out_idx,
                            int size,
                            long2 strides,
                            bool desc,
                            uint tid_y,
                            uint lid) {
  using KeyT = typename float_key_bits<T>::type;
  constexpr int ELEMS_PER_TG = TPTG * TN;
  static_assert(ELEMS_PER_TG <= 32767, "packed (idx << 1) | neg_zero requires ELEMS_PER_TG <= 32767");
  const long base_in = long(tid_y) * strides.y;
  for (int i = int(lid); i < ELEMS_PER_TG; i += TPTG) {
    if (i < size) {
      bool neg_zero = false;
      tgv[i] = to_stable_float_key(inp[base_in + i * strides.x], desc, neg_zero);
      // For distinct indices i_a != i_b, (i_a << 1) | f_a < (i_b << 1) | f_b
      // iff i_a < i_b, and max value (2 * 32766 + 1 = 65533) < ~ushort(0).
      tgi[i] = ushort((uint(i) << 1) | uint(neg_zero));
    } else {
      tgv[i] = sort_init<KeyT>(false);
      tgi[i] = ~ushort(0);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  block_merge_sort<KeyT, ushort, TPTG, TN, true>(tgv, tgi, lid, false);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const long base_out = long(tid_y) * long(size);
  for (int i = int(lid); i < size; i += TPTG) {
    const ushort packed_i = tgi[i];
    out_vals[base_out + i] = from_stable_float_key<T>(tgv[i], desc, (packed_i & 1u) != 0);
    out_idx[base_out + i] = long(packed_i >> 1);
  }
}

template <typename T,
          short TPTG,
          short TN,
          bool STABLE,
          ::metal::enable_if_t<!(STABLE && ::metal::is_floating_point_v<T>), bool> = true>
inline void sort_block_impl(const device T* inp,
                            threadgroup T* tgv,
                            threadgroup ushort* tgi,
                            device T* out_vals,
                            device long* out_idx,
                            int size,
                            long2 strides,
                            bool desc,
                            uint tid_y,
                            uint lid) {
  sort_block_body<T, TPTG, TN, STABLE>(inp, tgv, tgi, size, strides.x, strides.y, desc, tid_y, lid);
  const long base_out = long(tid_y) * long(size);
  for (int i = int(lid); i < size; i += TPTG) {
    out_vals[base_out + i] = tgv[i];
    out_idx[base_out + i] = long(tgi[i]);
  }
}

template <typename T, short TPTG, short TN, bool STABLE>
kernel void sort_block(const device T* inp [[buffer(0)]],
                       device T* out_vals [[buffer(1)]],
                       device long* out_idx [[buffer(2)]],
                       constant int& size [[buffer(3)]],
                       constant long2& strides [[buffer(4)]],
                       constant bool& desc [[buffer(5)]],
                       uint3 tid [[threadgroup_position_in_grid]],
                       uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr int ELEMS_PER_TG = TPTG * TN;
  using StorageT =
      ::metal::conditional_t<STABLE&& ::metal::is_floating_point_v<T>, typename float_key_bits<T>::type, T>;
  threadgroup StorageT tgv[ELEMS_PER_TG];
  threadgroup ushort tgi[ELEMS_PER_TG];
  sort_block_impl<T, TPTG, TN, STABLE>(inp, tgv, tgi, out_vals, out_idx, size, strides, desc, tid.y, lid.x);
}

// =============================================================================
// 6. Path 2 - multi-block merge kernels
//
// Segment is split into n_blocks = ceil(size / ELEMS_PER_TG) blocks.
//   mb_sort_block sorts each block independently (one threadgroup per block).
//   mb_merge      repeatedly merges adjacent pairs of sorted runs, doubling
//                 the run size each pass. dims.y (merge_tiles) tells each
//                 threadgroup which pair of runs it's merging. Host
//                 ping-pongs input/output buffers across passes and uses
//                 mb_merge_final on the last pass to emit long indices
//                 directly (skipping a separate index-widen copy).
// =============================================================================

template <typename T, typename IdxT, short TPTG, short TN, bool STABLE>
kernel void mb_sort_block(const device T* inp [[buffer(0)]],
                          device T* dv [[buffer(1)]],
                          device IdxT* di [[buffer(2)]],
                          constant int& size [[buffer(3)]],
                          constant long2& strides [[buffer(4)]],
                          constant bool& desc [[buffer(5)]],
                          uint3 tid [[threadgroup_position_in_grid]],
                          uint3 lid [[thread_position_in_threadgroup]]) {
  const long stride_sort = strides.x;
  const long stride_seg = strides.y;
  constexpr int ELEMS_PER_TG = TPTG * TN;
  T init = sort_init<T>(desc);
  long seg = tid.y * stride_seg;
  int blk = tid.x * ELEMS_PER_TG;
  threadgroup T tgv[ELEMS_PER_TG];
  threadgroup IdxT tgi[ELEMS_PER_TG];
  for (int i = lid.x; i < ELEMS_PER_TG; i += TPTG) {
    int g = blk + i;
    tgv[i] = g < size ? inp[seg + g * stride_sort] : init;
    tgi[i] = g < size ? IdxT(g) : ~IdxT(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  block_merge_sort<T, IdxT, TPTG, TN, STABLE>(tgv, tgi, lid.x, desc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int row = tid.y * size;
  for (int i = lid.x; i < ELEMS_PER_TG; i += TPTG) {
    int g = blk + i;
    if (g < size) {
      dv[row + g] = tgv[i];
      di[row + g] = tgi[i];
    }
  }
}

template <typename T, typename InIdxT, short TPTG, short TN>
inline void mb_merge_body(const device T* vi,
                          const device InIdxT* ii,
                          threadgroup T* tgv,
                          threadgroup InIdxT* tgi,
                          int size,
                          int merge_tiles,
                          uint tg_x,
                          bool desc,
                          uint lid) {
  constexpr int ELEMS_PER_TG = TPTG * TN;
  T init = sort_init<T>(desc);

  // Locate the merge group (mg) and our tile inside it (ml). The merge group
  // covers [g_start, g_start + g_span); A is its first half, B is its second.
  const int mg = tg_x / merge_tiles;
  const int ml = tg_x % merge_tiles;
  const int g_start = ELEMS_PER_TG * merge_tiles * mg;
  const int g_span = ELEMS_PER_TG * merge_tiles;
  const int A0 = min(size, g_start);
  const int A1 = min(size, g_start + g_span / 2);
  const int B1 = min(size, g_start + g_span);
  const int asz0 = A1 - A0, bsz0 = B1 - A1;
  const int diag_lo = min(asz0 + bsz0, ELEMS_PER_TG * ml);
  const int diag_hi = min(asz0 + bsz0, ELEMS_PER_TG * (ml + 1));

  // TG-wide partition: every thread does the same binary search over device
  // memory in registers. Cheaper than the lid.x==0 broadcast: same result, no
  // barriers, no narrowing through InIdxT (which would corrupt at sort_size
  // = 65536 where Ast/Aed can equal size).
  const int Ast = A0 + merge_partition(vi + A0, vi + A1, asz0, bsz0, diag_lo, desc);
  const int Aed = A0 + merge_partition(vi + A0, vi + A1, asz0, bsz0, diag_hi, desc);
  const int Bst = min(size, A0 + A1 + diag_lo - Ast);
  const int Bed = min(size, A0 + A1 + diag_hi - Aed);
  const int Asz = Aed - Ast, Bsz = Bed - Bst;

  for (int x = lid; x < ELEMS_PER_TG; x += TPTG) {
    if (x < Asz + Bsz) {
      bool fromA = x < Asz;
      tgv[x] = fromA ? vi[Ast + x] : vi[Bst + x - Asz];
      tgi[x] = fromA ? ii[Ast + x] : ii[Bst + x - Asz];
    } else {
      tgv[x] = init;
      tgi[x] = InIdxT(0);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int md = min(Asz + Bsz, TN * int(lid));
  int ap = merge_partition(tgv, tgv + Asz, Asz, Bsz, md, desc);
  thread T lv[TN];
  thread InIdxT li[TN];
  merge_step<T, InIdxT, TN>(
      tgv + ap, tgv + Asz + md - ap, tgi + ap, tgi + Asz + md - ap, Asz - ap, Bsz - md + ap, lv, li, desc);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < TN; ++i) {
    tgv[lid * TN + i] = lv[i];
    tgi[lid * TN + i] = li[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T, typename InIdxT, typename OutIdxT, short TPTG, short TN>
kernel void mb_merge(const device T* vi [[buffer(0)]],
                     const device InIdxT* ii [[buffer(1)]],
                     device T* vo [[buffer(2)]],
                     device OutIdxT* io [[buffer(3)]],
                     constant int3& dims [[buffer(4)]],
                     constant bool& desc [[buffer(5)]],
                     uint3 tid [[threadgroup_position_in_grid]],
                     uint3 lid [[thread_position_in_threadgroup]]) {
  const int size = dims.x;
  const int merge_tiles = dims.y;
  constexpr int ELEMS_PER_TG = TPTG * TN;
  vi += tid.y * size;
  ii += tid.y * size;
  vo += tid.y * size;
  io += tid.y * size;

  threadgroup T tgv[ELEMS_PER_TG];
  threadgroup InIdxT tgi[ELEMS_PER_TG];
  mb_merge_body<T, InIdxT, TPTG, TN>(vi, ii, tgv, tgi, size, merge_tiles, tid.x, desc, lid.x);

  int base = tid.x * ELEMS_PER_TG;
  for (int i = lid.x; i < ELEMS_PER_TG; i += TPTG) {
    int g = base + i;
    if (g < size) {
      vo[g] = tgv[i];
      io[g] = OutIdxT(tgi[i]);
    }
  }
}

// TODO: reuse DEFAULT_ILP from c10/metal/common.h for TN
#define INSTANTIATE_SORT_VARIANT(T, TPTG, TN, STABLE, SUFFIX)                                                  \
  template[[host_name("sort_block_" #T "_tptg" #TPTG SUFFIX)]] kernel void sort_block<T, TPTG, TN, STABLE>(    \
      const device T*, device T*, device long*, constant int&, constant long2&, constant bool&, uint3, uint3); \
  template[[host_name("mb_sort_block_" #T "_tptg" #TPTG SUFFIX)]] kernel void                                  \
  mb_sort_block<T, uint, TPTG, TN, STABLE>(                                                                    \
      const device T*, device T*, device uint*, constant int&, constant long2&, constant bool&, uint3, uint3); \
  template [[host_name("mb_sort_block_" #T "_tptg" #TPTG "_u16" SUFFIX)]]                                      \
  kernel void mb_sort_block<T, ushort, TPTG, TN, STABLE>(                                                      \
      const device T*, device T*, device ushort*, constant int&, constant long2&, constant bool&, uint3, uint3);

#define INSTANTIATE_MERGE(T, TPTG, TN)                                                                                 \
  template [[host_name("mb_merge_" #T "_tptg" #TPTG)]]                                                                 \
  kernel void mb_merge<T, uint, uint, TPTG, TN>(                                                                       \
      const device T*, const device uint*, device T*, device uint*, constant int3&, constant bool&, uint3, uint3);     \
  template [[host_name("mb_merge_final_" #T "_tptg" #TPTG)]]                                                           \
  kernel void mb_merge<T, uint, long, TPTG, TN>(                                                                       \
      const device T*, const device uint*, device T*, device long*, constant int3&, constant bool&, uint3, uint3);     \
  template [[host_name("mb_merge_" #T "_tptg" #TPTG "_u16")]]                                                          \
  kernel void mb_merge<T, ushort, ushort, TPTG, TN>(                                                                   \
      const device T*, const device ushort*, device T*, device ushort*, constant int3&, constant bool&, uint3, uint3); \
  template [[host_name("mb_merge_final_" #T "_tptg" #TPTG "_u16")]]                                                    \
  kernel void mb_merge<T, ushort, long, TPTG, TN>(                                                                     \
      const device T*, const device ushort*, device T*, device long*, constant int3&, constant bool&, uint3, uint3);

#define INSTANTIATE_SORT(T, TPTG, TN)                    \
  INSTANTIATE_SORT_VARIANT(T, TPTG, TN, false, "")       \
  INSTANTIATE_SORT_VARIANT(T, TPTG, TN, true, "_stable") \
  INSTANTIATE_MERGE(T, TPTG, TN)

#define INSTANTIATE_ALL_TPTG(T) \
  INSTANTIATE_SORT(T, 32, 4)    \
  INSTANTIATE_SORT(T, 64, 4)    \
  INSTANTIATE_SORT(T, 128, 4)   \
  INSTANTIATE_SORT(T, 256, 4)   \
  INSTANTIATE_SORT(T, 512, 4)

#define INSTANTIATE_ALL_TPTG_1024(T) \
  INSTANTIATE_ALL_TPTG(T)            \
  INSTANTIATE_SORT(T, 1024, 4)

INSTANTIATE_ALL_TPTG_1024(float);
INSTANTIATE_ALL_TPTG_1024(half);
INSTANTIATE_ALL_TPTG_1024(bfloat);
INSTANTIATE_ALL_TPTG_1024(int);
INSTANTIATE_ALL_TPTG(long);
INSTANTIATE_ALL_TPTG_1024(short);
INSTANTIATE_ALL_TPTG_1024(char);
INSTANTIATE_ALL_TPTG_1024(uchar);
INSTANTIATE_ALL_TPTG_1024(bool);
INSTANTIATE_ALL_TPTG_1024(ushort);
INSTANTIATE_ALL_TPTG_1024(uint);
INSTANTIATE_ALL_TPTG(ulong);
