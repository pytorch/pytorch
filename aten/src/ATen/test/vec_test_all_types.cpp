#include <ATen/test/vec_test_all_types.h>
#include <c10/util/irange.h>
#include <type_traits>
#include <utility>
namespace {
#if GTEST_HAS_TYPED_TEST
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CPU_CAPABILITY_SVE256)
    template <typename T>
    class NeonDtypes : public ::testing::Test {};
    using NeonTestedTypes = ::testing::Types<
        std::pair<vfloat, float32x4_t>,
        std::pair<vdouble, float64x2_t>,
        std::pair<vlong, int64x2_t>,
        std::pair<vint, int32x4_t>,
        std::pair<vshort, int16x8_t>,
        std::pair<VecType<int8_t>, int8x16_t>,
        std::pair<VecType<uint8_t>, uint8x16_t>
#if !defined(C10_MOBILE)
        , std::pair<vHalf, float16x8_t>,
        std::pair<vBFloat16, at::vec::at_bfloat16x8_t>
#endif
        >;
    TYPED_TEST_SUITE(NeonDtypes, NeonTestedTypes);
    TYPED_TEST(NeonDtypes, UsesNeon) {
        using vec = typename TypeParam::first_type;
        using native_vec = typename TypeParam::second_type;
        using VT = ValueType<vec>;
        EXPECT_TRUE(at::vec::is_vec_specialized_for<VT>::value);
        EXPECT_EQ(vec::size(), 16 / sizeof(VT));
        EXPECT_TRUE((std::is_convertible_v<vec, native_vec>));
    }
    TYPED_TEST(NeonDtypes, LaneOperations) {
        using vec = typename TypeParam::first_type;
        using VT = ValueType<vec>;
        ASSERT_TRUE(at::vec::is_vec_specialized_for<VT>::value);
        ASSERT_EQ(vec::size() * sizeof(VT), 16);
        CACHE_ALIGN VT actual[vec::size()];
        const auto a = vec::arange(VT(1), VT(1));
        const auto b = vec::arange(VT(17), VT(1));
        a.store(actual);
        for (const auto i : c10::irange(vec::size())) {
            EXPECT_EQ(actual[i], VT(i + 1));
        }
        const auto blended = vec::template blend<0x5555>(a, b);
        blended.store(actual);
        for (const auto i : c10::irange(vec::size())) {
            EXPECT_EQ(actual[i], VT(i + (i % 2 == 0 ? 17 : 1)));
        }
        for (const auto count : c10::irange(vec::size() + 1)) {
            vec::set(a, b, count).store(actual);
            for (const auto i : c10::irange(vec::size())) {
                EXPECT_EQ(actual[i], VT(i + (i < count ? 17 : 1))) << "count=" << count;
            }
            a.store(actual);
            vec::loadu(actual, count).store(actual);
            for (const auto i : c10::irange(vec::size())) {
                EXPECT_EQ(actual[i], VT(i < count ? i + 1 : 0)) << "count=" << count;
            }
        }
    }
    TYPED_TEST(NeonDtypes, BitPreservingCast) {
        using vec = typename TypeParam::first_type;
        using VT = ValueType<vec>;
        CACHE_ALIGN uint8_t input[16];
        CACHE_ALIGN uint8_t actual[16];
        for (const auto i : c10::irange(16)) {
            input[i] = static_cast<uint8_t>(0x81 + i * 17);
        }
        const auto source = vec::loadu(input);
        const auto bytes = at::vec::cast<int8_t>(source);
        bytes.store(actual);
        for (const auto i : c10::irange(16)) {
            EXPECT_EQ(actual[i], input[i]);
        }
        at::vec::cast<VT>(bytes).store(actual);
        for (const auto i : c10::irange(16)) {
            EXPECT_EQ(actual[i], input[i]);
        }
    }
    template <typename T>
    class NeonIntegers : public ::testing::Test {};
    using NeonIntegerTypes = ::testing::Types<
        vlong, vint, vshort, VecType<int8_t>, VecType<uint8_t>>;
    TYPED_TEST_SUITE(NeonIntegers, NeonIntegerTypes);
    TYPED_TEST(NeonIntegers, ArithmeticAndShifts) {
        using vec = TypeParam;
        using VT = ValueType<vec>;
        using UVT = std::make_unsigned_t<VT>;
        constexpr int bits = sizeof(VT) * 8;
        const int counts[] = {-1, 0, 1, bits - 1, bits, bits + 1};
        CACHE_ALIGN VT input[vec::size()];
        CACHE_ALIGN VT operands[vec::size()];
        CACHE_ALIGN VT shifts[vec::size()];
        CACHE_ALIGN VT actual[vec::size()];
        for (const auto i : c10::irange(vec::size())) {
            input[i] = VT(std::is_signed_v<VT> ? -i - 3 : i + 3);
            operands[i] = VT(i % 3 + 1);
        }
        const auto a = vec::loadu(input);
        const auto operand = vec::loadu(operands);
        (a * operand).store(actual);
        for (const auto i : c10::irange(vec::size())) {
            EXPECT_EQ(actual[i], VT(input[i] * operands[i]));
        }
        (a / operand).store(actual);
        for (const auto i : c10::irange(vec::size())) {
            EXPECT_EQ(actual[i], VT(input[i] / operands[i]));
        }
        (~a).store(actual);
        for (const auto i : c10::irange(vec::size())) {
            EXPECT_EQ(actual[i], VT(~input[i]));
        }
        for (const auto count : counts) {
            std::fill_n(shifts, vec::size(), VT(count));
            const auto b = vec::loadu(shifts);
            (a >> b).store(actual);
            const int right = static_cast<int>(std::min(
                UVT(count), UVT(std::is_signed_v<VT> ? bits - 1 : bits)));
            for (const auto i : c10::irange(vec::size())) {
                EXPECT_EQ(actual[i], VT(input[i] >> right)) << "count=" << count;
            }
            (a << b).store(actual);
            for (const auto i : c10::irange(vec::size())) {
                const VT expected = UVT(count) >= bits
                    ? VT(0) : VT(UVT(input[i]) << count);
                EXPECT_EQ(actual[i], expected) << "count=" << count;
            }
        }
    }
    TEST(NeonInt64, MultiplyWrapping) {
        const int64_t input[] = {
            std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()};
        const int64_t operands[] = {2, -1};
        const int64_t expected[] = {-2, std::numeric_limits<int64_t>::min()};
        int64_t actual[vlong::size()];
        (vlong::loadu(input) * vlong::loadu(operands)).store(actual);
        for (const auto i : c10::irange(vlong::size())) {
            EXPECT_EQ(actual[i], expected[i]);
        }
    }
    TEST(NeonUint8, RightShiftBoundaries) {
        using vec = VecType<uint8_t>;
        const uint8_t counts[] = {0, 1, 7, 8, 9, 127, 128, 255};
        CACHE_ALIGN uint8_t input[vec::size()];
        CACHE_ALIGN uint8_t shifts[vec::size()];
        CACHE_ALIGN uint8_t actual[vec::size()];
        for (const auto i : c10::irange(vec::size())) {
            input[i] = static_cast<uint8_t>(128 + i * 7);
            shifts[i] = counts[i % 8];
        }
        (vec::loadu(input) >> vec::loadu(shifts)).store(actual);
        for (const auto i : c10::irange(vec::size())) {
            const auto expected = shifts[i] >= 8 ? 0 : unsigned(input[i]) >> shifts[i];
            EXPECT_EQ(actual[i], expected) << "lane=" << i;
        }
    }
#endif
    template <typename T>
    class Memory : public ::testing::Test {};
    template <typename T>
    class Gather : public ::testing::Test {};
    template <typename T>
    class Arithmetic : public ::testing::Test {};
    template <typename T>
    class Comparison : public ::testing::Test {};
    template <typename T>
    class Bitwise : public ::testing::Test {};
    template <typename T>
    class MinMax : public ::testing::Test {};
    template <typename T>
    class Nan : public ::testing::Test {};
    template <typename T>
    class Interleave : public ::testing::Test {};
    template <typename T>
    class SignManipulation : public ::testing::Test {};
    template <typename T>
    class SignManipulationHalfPrecision : public ::testing::Test {};
    template <typename T>
    class Rounding : public ::testing::Test {};
    template <typename T>
    class SqrtAndReciprocal : public ::testing::Test {};
    template <typename T>
    class SqrtAndReciprocalReal : public ::testing::Test {};
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CPU_CAPABILITY_SVE256)
    template <typename T>
    class ReciprocalReducedFloat : public ::testing::Test {};
#endif
    template <typename T>
    class FractionAndRemainderReal : public ::testing::Test {};
    template <typename T>
    class Trigonometric : public ::testing::Test {};
    template <typename T>
    class ErrorFunctions : public ::testing::Test {};
    template <typename T>
    class Exponents : public ::testing::Test {};
    template <typename T>
    class Hyperbolic : public ::testing::Test {};
    template <typename T>
    class InverseTrigonometric : public ::testing::Test {};
    template <typename T>
    class InverseTrigonometricReal : public ::testing::Test {};
    template <typename T>
    class LGamma : public ::testing::Test {};
    template <typename T>
    class Logarithm : public ::testing::Test {};
    template <typename T>
    class LogarithmReals : public ::testing::Test {};
    template <typename T>
    class Pow : public ::testing::Test {};
    template <typename T>
    class RangeFactories : public ::testing::Test {};
    template <typename T>
    class BitwiseFloatsAdditional : public ::testing::Test {};
    template <typename T>
    class BitwiseFloatsAdditional2 : public ::testing::Test {};
    template <typename T>
    class RealTests : public ::testing::Test {};
    template <typename T>
    class ComplexTests : public ::testing::Test {};
    template <typename T>
    class QuantizationTests : public ::testing::Test {};
    template <typename T>
    class Quantization8BitTests : public ::testing::Test {};
    template <typename T>
    class Quantization8BitWithTailTests : public ::testing::Test {};
    template <typename T>
    class FunctionalTests : public ::testing::Test {};
    template <typename T>
    class FunctionalTestsReducedFloat : public ::testing::Test {};
    template <typename T>
    class InfiniteTests : public ::testing::Test {};
    template <typename T>
    class VecConvertTests : public ::testing::Test {};
    template <typename T>
    class VecConvertTestsReducedFloat : public ::testing::Test {};
    template <typename T>
    class VecConvertTests8Bit : public ::testing::Test {};
    template <typename T>
    class VecMaskTests : public ::testing::Test {};
    using RealFloatTestedTypes = ::testing::Types<vfloat, vdouble>;
    using RealFloatReducedFloatTestedTypes = ::testing::Types<vfloat, vdouble, vBFloat16, vHalf>;
    using FloatTestedTypes = ::testing::Types<vfloat, vdouble, vcomplex, vcomplexDbl>;
    using ALLTestedTypes = ::testing::Types<vfloat, vdouble, vcomplex, vlong, vint, vshort, vqint8, vquint8, vqint>;
    using QuantTestedTypes = ::testing::Types<vqint8, vquint8, vqint>;
    using Quantization8BitTestedTypes = ::testing::Types<vqint8, vquint8>;
#if (defined(CPU_CAPABILITY_AVX2) ||  defined(CPU_CAPABILITY_AVX512))  && !defined(_MSC_VER)
    using Quantization8BitWithTailTestedTypes =
        ::testing::Types<vqint8, vquint8>;
#endif
    using RealFloatIntTestedTypes = ::testing::Types<vfloat, vdouble, vlong, vint, vshort>;
    using RealFloatIntReducedFloatTestedTypes = ::testing::Types<vfloat, vdouble, vlong, vint, vshort, vBFloat16, vHalf>;
    using FloatIntTestedTypes = ::testing::Types<vfloat, vdouble, vcomplex, vcomplexDbl, vlong, vint, vshort>;
    using ComplexTypes = ::testing::Types<vcomplex, vcomplexDbl>;
    using ReducedFloatTestedTypes = ::testing::Types<vBFloat16, vHalf>;
    TYPED_TEST_SUITE(Memory, ALLTestedTypes);
    TYPED_TEST_SUITE(Gather, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Arithmetic, FloatIntTestedTypes);
    TYPED_TEST_SUITE(Comparison, RealFloatIntReducedFloatTestedTypes);
    TYPED_TEST_SUITE(Bitwise, FloatIntTestedTypes);
    TYPED_TEST_SUITE(MinMax, RealFloatIntTestedTypes);
    TYPED_TEST_SUITE(Nan, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Interleave, RealFloatIntTestedTypes);
    TYPED_TEST_SUITE(SignManipulation, FloatIntTestedTypes);
    TYPED_TEST_SUITE(SignManipulationHalfPrecision, ReducedFloatTestedTypes);
    TYPED_TEST_SUITE(Rounding, RealFloatTestedTypes);
    TYPED_TEST_SUITE(SqrtAndReciprocal, FloatTestedTypes);
    TYPED_TEST_SUITE(SqrtAndReciprocalReal, RealFloatTestedTypes);
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CPU_CAPABILITY_SVE256)
    TYPED_TEST_SUITE(ReciprocalReducedFloat, ReducedFloatTestedTypes);
#endif
    TYPED_TEST_SUITE(FractionAndRemainderReal, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Trigonometric, RealFloatTestedTypes);
    TYPED_TEST_SUITE(ErrorFunctions, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Exponents, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Hyperbolic, RealFloatTestedTypes);
    TYPED_TEST_SUITE(InverseTrigonometricReal, RealFloatTestedTypes);
    TYPED_TEST_SUITE(InverseTrigonometric, FloatTestedTypes);
    TYPED_TEST_SUITE(LGamma, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Logarithm, FloatTestedTypes);
    TYPED_TEST_SUITE(LogarithmReals, RealFloatTestedTypes);
    TYPED_TEST_SUITE(Pow, RealFloatTestedTypes);
    TYPED_TEST_SUITE(RealTests, RealFloatTestedTypes);
    TYPED_TEST_SUITE(RangeFactories, FloatIntTestedTypes);
    TYPED_TEST_SUITE(BitwiseFloatsAdditional, RealFloatReducedFloatTestedTypes);
    TYPED_TEST_SUITE(BitwiseFloatsAdditional2, FloatTestedTypes);
    TYPED_TEST_SUITE(QuantizationTests, QuantTestedTypes);
    TYPED_TEST_SUITE(Quantization8BitTests, Quantization8BitTestedTypes);
    TYPED_TEST_SUITE(InfiniteTests, RealFloatTestedTypes);
#if (defined(CPU_CAPABILITY_AVX2) ||  defined(CPU_CAPABILITY_AVX512))  && !defined(_MSC_VER)
    TYPED_TEST_SUITE(
        Quantization8BitWithTailTests,
        Quantization8BitWithTailTestedTypes);
#endif
    TYPED_TEST_SUITE(FunctionalTests, RealFloatIntTestedTypes);
    TYPED_TEST_SUITE(FunctionalTestsReducedFloat, ReducedFloatTestedTypes);
    TYPED_TEST_SUITE(VecConvertTests, RealFloatIntTestedTypes);
    TYPED_TEST_SUITE(VecConvertTestsReducedFloat, ReducedFloatTestedTypes);
    using Int8TestedTypes = ::testing::Types<VecType<int8_t>, VecType<uint8_t>>;
    TYPED_TEST_SUITE(VecConvertTests8Bit, Int8TestedTypes);
    TYPED_TEST_SUITE(VecMaskTests, RealFloatIntTestedTypes);
    TYPED_TEST(Memory, UnAlignedLoadStore) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr size_t b_size = vec::size() * sizeof(VT);
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN unsigned char ref_storage[128 * b_size];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN unsigned char storage[128 * b_size];
        auto seed = TestSeed();
        ValueGen<unsigned char> generator(seed);
        for (auto& x : ref_storage) {
            x = generator.get();
        }
        // test counted load stores
#if defined(CPU_CAPABILITY_VSX) || defined(CPU_CAPABILITY_ZVECTOR)
        for (int i = 1; i < 2 * vec::size(); i++) {
            vec v = vec::loadu(ref_storage, i);
            v.store(storage);
            size_t count = std::min(i * sizeof(VT), b_size);
            bool cmp = (std::memcmp(ref_storage, storage, count) == 0);
            ASSERT_TRUE(cmp) << "Failure Details:\nTest Seed to reproduce: " << seed
                << "\nCount: " << i;
            if (::testing::Test::HasFailure()) {
                break;
            }
            // clear storage
            std::memset(storage, 0, b_size);
        }
#endif
        // testing unaligned load store
        for (size_t offset = 0; offset < b_size; offset += 1) {
            unsigned char* p1 = ref_storage + offset;
            unsigned char* p2 = storage + offset;
            for (; p1 + b_size <= std::end(ref_storage); p1 += b_size, p2 += b_size) {
                vec v = vec::loadu(p1);
                v.store(p2);
            }
            size_t written = p1 - ref_storage - offset;
            bool cmp = (std::memcmp(ref_storage + offset, storage + offset, written) == 0);
            ASSERT_TRUE(cmp) << "Failure Details:\nTest Seed to reproduce: " << seed
                << "\nMismatch at unaligned offset: " << offset;
            if (::testing::Test::HasFailure()) {
                break;
            }
            // clear storage
            std::memset(storage, 0, sizeof storage);
        }
    }
    TYPED_TEST(Gather, MaskGatherUsesSignBit) {
        using vec = TypeParam;
        using VT = ValueType<vec>;
        using int_t = at::vec::int_same_size_t<VT>;
        using ivec = at::vec::Vectorized<int_t>;
        constexpr auto size = vec::size();
        CACHE_ALIGN VT base[size];
        CACHE_ALIGN VT actual[size];
        CACHE_ALIGN int_t index[size];
        CACHE_ALIGN int_t mask_bits[size];
        constexpr int_t masks[] = {
            0,
            1,
            std::numeric_limits<int_t>::min(),
            -1,
        };
        for (const auto i : c10::irange(size)) {
            base[i] = static_cast<VT>(i + 1);
            index[i] = static_cast<int_t>(i);
            mask_bits[i] = masks[i % std::size(masks)];
        }
        auto mask = at::vec::cast<VT>(ivec::loadu(mask_bits));
        at::vec::mask_gather<sizeof(VT)>(
            vec(-1), base, ivec::loadu(index), mask).store(actual);
        CACHE_ALIGN VT mask_after[size];
        mask.store(mask_after);
        for (const auto i : c10::irange(size)) {
            const VT expected = mask_bits[i] < 0 ? base[i] : VT(-1);
            ASSERT_EQ(expected, actual[i]);
            ASSERT_EQ(mask_bits[i], c10::bit_cast<int_t>(mask_after[i]));
        }
    }
    TYPED_TEST(SignManipulation, Absolute) {
        using vec = TypeParam;
        bool checkRelativeErr = is_complex<ValueType<TypeParam>>();
        test_unary<vec>(
            NAME_INFO(absolute), RESOLVE_OVERLOAD(local_abs),
            [](vec v) { return v.abs(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, checkRelativeErr),
            RESOLVE_OVERLOAD(filter_int_minimum));
    }
    TYPED_TEST(SignManipulation, Negate) {
        using vec = TypeParam;
        // negate overflows for minimum on int and long
        test_unary<vec>(
            NAME_INFO(negate), std::negate<ValueType<vec>>(),
            [](vec v) { return v.neg(); },
            createDefaultUnaryTestCase<vec>(TestSeed()),
            RESOLVE_OVERLOAD(filter_int_minimum));
        test_unary<vec>(
            NAME_INFO(negate), std::negate<ValueType<vec>>(),
            [](vec v) { return -v; },
            createDefaultUnaryTestCase<vec>(TestSeed()),
            RESOLVE_OVERLOAD(filter_int_minimum));
    }
    TYPED_TEST(SignManipulationHalfPrecision, AbsNegate) {
      typedef enum  {
        ABS,
        NEGATE
      } SignOpType;
      using vec = TypeParam;
      using VT = UholdType<TypeParam>;
      using RT = float; // reference
      float atol = 0.01f;
      float rtol = 0.01f;

      auto cmp = [&](RT ref, VT val) {
        return std::abs(ref - RT(val)) <= atol + rtol * std::abs(val);
      };

#define APPLY_FN_AND_STORE(VEC_TYPE)                            \
      [&](SignOpType op_type, VEC_TYPE& x_fp_vec, void *x_fp) { \
        if (op_type == SignOpType::NEGATE) {                    \
          x_fp_vec.neg().store(x_fp);                           \
        } else {                                                \
          x_fp_vec.abs().store(x_fp);                           \
        }                                                       \
      }

      auto apply_fn_and_store_ref = APPLY_FN_AND_STORE(vfloat);
      auto apply_fn_and_store_half = APPLY_FN_AND_STORE(vec);

      auto half_precision_ut = [&](SignOpType op_type) {
        constexpr auto N = vec::size();
        CACHE_ALIGN RT x_fp[N];
        CACHE_ALIGN VT x_hp[N] = {};
        auto seed = TestSeed();
        ValueGen<RT> generator(RT(-1), RT(1), seed);
        for (const auto i : c10::irange(N)) {
            x_fp[i] = generator.get();
            x_hp[i] = VT(x_fp[i]);
        }
        auto x_fp_vec = vfloat::loadu(x_fp);
        apply_fn_and_store_ref(op_type, x_fp_vec, x_fp);
        x_fp_vec = vfloat::loadu(x_fp + vfloat::size());
        apply_fn_and_store_ref(op_type, x_fp_vec, x_fp + vfloat::size());

        auto x_hp_vec = vec::loadu(x_hp);
        apply_fn_and_store_half(op_type, x_hp_vec, x_hp);

        for (int64_t len = 0; len < N; len++) {
            ASSERT_TRUE(cmp(x_fp[len], x_hp[len])) << "Failure Details:\nTest Seed to reproduce: " << seed
                << "\nabs/negate, Length: " << len << "; fp32: " << x_fp[len] << "; bf16/fp16: " << RT(x_hp[len]);
        }
      };

      half_precision_ut(SignOpType::ABS);
      half_precision_ut(SignOpType::NEGATE);
    }
    TYPED_TEST(Rounding, Round) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        UVT case1 = -658.5f;
        UVT exp1 = -658.f;
        UVT case2 = -657.5f;
        UVT exp2 = -658.f;
        auto test_case = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-1000, 1000}} })
            .addCustom({ {case1},exp1 })
            .addCustom({ {case2},exp2 })
            .setTrialCount(64000)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(round),
            RESOLVE_OVERLOAD(at::native::round_impl),
            [](vec v) { return v.round(); },
            test_case);
    }
    TYPED_TEST(Rounding, Ceil) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(ceil),
            RESOLVE_OVERLOAD(std::ceil),
            [](vec v) { return v.ceil(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Rounding, Floor) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(floor),
            RESOLVE_OVERLOAD(std::floor),
            [](vec v) { return v.floor(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Rounding, Trunc) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(trunc),
            RESOLVE_OVERLOAD(std::trunc),
            [](vec v) { return v.trunc(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(SqrtAndReciprocal, Sqrt) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(sqrt),
            RESOLVE_OVERLOAD(local_sqrt),
            [](vec v) { return v.sqrt(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(SqrtAndReciprocalReal, RSqrt) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(rsqrt),
            rsqrt<ValueType<vec>>,
            [](vec v) { return v.rsqrt(); },
            createDefaultUnaryTestCase<vec>(TestSeed()),
            RESOLVE_OVERLOAD(filter_zero));
    }
    TYPED_TEST(SqrtAndReciprocalReal, Reciprocal) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(reciprocal),
            reciprocal<ValueType<vec>>,
            [](vec v) { return v.reciprocal(); },
            createDefaultUnaryTestCase<vec>(TestSeed()),
            RESOLVE_OVERLOAD(filter_zero));
    }
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CPU_CAPABILITY_SVE256)
    // Checks every positive and negative normal input against the exact result.
    // Results are computed in fp32 and rounded once, so they can exceed half a
    // ULP only by the small double rounding margin allowed here.
    template <typename vec, typename Exact, typename Op>
    void test_reduced_float_accuracy(bool positive_only, Exact exact, Op op) {
        using T = ValueType<vec>;
        constexpr int digits = std::numeric_limits<T>::digits;
        const double min_normal = static_cast<float>(std::numeric_limits<T>::min());
        const double max_finite = static_cast<float>(std::numeric_limits<T>::max());
        const auto n = static_cast<size_t>(vec::size());
        std::vector<uint16_t> bits(n);
        std::vector<T> out(n);
        for (uint32_t i = 0; i < 65536; i++) {
            std::fill(bits.begin(), bits.end(), static_cast<uint16_t>(i));
            T in;
            std::memcpy(&in, bits.data(), sizeof(T));
            const double x = static_cast<float>(in);
            if (!std::isfinite(x) || std::abs(x) < min_normal || (positive_only && x < 0)) {
                continue;
            }
            const double expected = exact(x);
            if (std::abs(expected) < min_normal || std::abs(expected) > max_finite) {
                continue;
            }
            op(vec::loadu(bits.data())).store(out.data());
            const double got = static_cast<float>(out[0]);
            const double ulp = std::ldexp(1.0, std::ilogb(expected) - (digits - 1));
            ASSERT_LE(std::abs(got - expected), (0.5 + 1e-3) * ulp)
                << "input " << x << " got " << got << " expected " << expected;
        }
    }
    TYPED_TEST(ReciprocalReducedFloat, Reciprocal) {
        using vec = TypeParam;
        test_reduced_float_accuracy<vec>(
            false,
            [](double x) { return 1.0 / x; },
            [](vec v) { return v.reciprocal(); });
    }
    TYPED_TEST(ReciprocalReducedFloat, RSqrt) {
        using vec = TypeParam;
        test_reduced_float_accuracy<vec>(
            true,
            [](double x) { return 1.0 / std::sqrt(x); },
            [](vec v) { return v.rsqrt(); });
    }
#endif
    TYPED_TEST(FractionAndRemainderReal, Frac) {
      using vec = TypeParam;
      test_unary<vec>(
          NAME_INFO(frac),
          RESOLVE_OVERLOAD(frac),
          [](vec v) { return v.frac(); },
          createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(FractionAndRemainderReal, Fmod) {
      using vec = TypeParam;
      test_binary<vec>(
          NAME_INFO(fmod),
          RESOLVE_OVERLOAD(std::fmod),
          [](const auto& v0, const auto& v1) { return vec(v0).fmod(v1); },
          createDefaultBinaryTestCase<vec>(TestSeed()),
          RESOLVE_OVERLOAD(filter_fmod));
    }
    TYPED_TEST(Trigonometric, Sin) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-4096, 4096}}, true, 1.2e-7f})
            .addDomain(CheckWithinDomains<UVT>{ { {-8192, 8192}}, true, 3.0e-7f})
            .setTrialCount(8000)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(sin),
            RESOLVE_OVERLOAD(std::sin),
            [](vec v) { return v.sin(); },
            test_case);
    }
    TYPED_TEST(Trigonometric, Cos) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-4096, 4096}}, true, 1.2e-7f})
            .addDomain(CheckWithinDomains<UVT>{ { {-8192, 8192}}, true, 3.0e-7f})
            .setTrialCount(8000)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(cos),
            RESOLVE_OVERLOAD(std::cos),
            [](vec v) { return v.cos(); },
            test_case);
    }
    TYPED_TEST(Trigonometric, Tan) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(tan),
            RESOLVE_OVERLOAD(std::tan),
            [](vec v) { return v.tan(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Hyperbolic, Tanh) {
        using vec = TypeParam;
// NOTE: Because SVE uses ACL logic, the precision changes, hence the adjusted tolerance.
#if defined(CPU_CAPABILITY_SVE256)
        using UVT = UvalueType<vec>;
        UVT tolerance = getDefaultTolerance<UVT>();
        test_unary<vec>(
            NAME_INFO(tanH),
            RESOLVE_OVERLOAD(std::tanh),
            [](vec v) { return v.tanh(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), tolerance));
#else
        test_unary<vec>(
            NAME_INFO(tanH),
            RESOLVE_OVERLOAD(std::tanh),
            [](vec v) { return v.tanh(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
#endif
    }
    TYPED_TEST(Hyperbolic, Sinh) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-88, 88}}, true, getDefaultTolerance<UVT>()})
            .setTrialCount(65536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(sinh),
            RESOLVE_OVERLOAD(std::sinh),
            [](vec v) { return v.sinh(); },
            test_case);
    }
    TYPED_TEST(Hyperbolic, Cosh) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-88, 88}}, true, getDefaultTolerance<UVT>()})
            .setTrialCount(65536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(cosh),
            RESOLVE_OVERLOAD(std::cosh),
            [](vec v) { return v.cosh(); },
            test_case);
    }
    TYPED_TEST(InverseTrigonometric, Asin) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        bool checkRelativeErr = is_complex<ValueType<TypeParam>>();
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-10, 10}}, checkRelativeErr, getDefaultTolerance<UVT>() })
            .setTrialCount(125536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(asin),
            RESOLVE_OVERLOAD(local_asin),
            [](vec v) { return v.asin(); },
            test_case);
    }
    TYPED_TEST(InverseTrigonometric, ACos) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        bool checkRelativeErr = is_complex<ValueType<TypeParam>>();
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-10, 10}}, checkRelativeErr, getDefaultTolerance<UVT>() })
            .setTrialCount(125536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(acos),
            RESOLVE_OVERLOAD(local_acos),
            [](vec v) { return v.acos(); },
            test_case);
    }
    TYPED_TEST(InverseTrigonometric, ATan) {
        bool checkRelativeErr = is_complex<ValueType<TypeParam>>();
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-100, 100}}, checkRelativeErr, getDefaultTolerance<UVT>()})
            .setTrialCount(65536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(atan),
            RESOLVE_OVERLOAD(std::atan),
            [](vec v) { return v.atan(); },
            test_case,
            RESOLVE_OVERLOAD(filter_zero));
    }
    TYPED_TEST(Logarithm, Log) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(log),
            RESOLVE_OVERLOAD(std::log),
            [](const vec& v) { return v.log(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(LogarithmReals, Log2) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(log2),
            RESOLVE_OVERLOAD(local_log2),
            [](const vec& v) { return v.log2(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Logarithm, Log10) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(log10),
            RESOLVE_OVERLOAD(std::log10),
            [](const vec& v) { return v.log10(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(LogarithmReals, Log1p) {
        using vec = TypeParam;
        using UVT = UvalueType<TypeParam>;
        auto test_case =
            TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {-1, 1000}}, true, getDefaultTolerance<UVT>()})
            .addDomain(CheckWithinDomains<UVT>{ { {1000, 1.e+30}}, true, getDefaultTolerance<UVT>()})
            .setTrialCount(65536)
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(log1p),
            RESOLVE_OVERLOAD(std::log1p),
            [](const vec& v) { return v.log1p(); },
            test_case);
    }
    TYPED_TEST(Exponents, Exp) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(exp),
            RESOLVE_OVERLOAD(std::exp),
            [](const vec& v) { return v.exp(); },
            createDefaultUnaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Exponents, Expm1) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(expm1),
            RESOLVE_OVERLOAD(std::expm1),
            [](const vec& v) { return v.expm1(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(Exponents, ExpU20) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        using UVT = UvalueType<TypeParam>;

        // Explicit edge values
        VT v_too_small = VT(-100.0); // much less than -87.3
        VT exp_too_small = std::exp(v_too_small);
        VT v_neg_edge = VT(-0x1.5d5e2ap+6f);   // just at the edge
        VT exp_neg_edge = std::exp(v_neg_edge);
        VT v_zero = VT(0.0);         // middle, normal case
        VT exp_zero = std::exp(v_zero);
        VT v_pos_edge = VT(0x1.5d5e2ap+6f);    // just at the edge
        VT exp_pos_edge = std::exp(v_pos_edge);
        VT v_too_large = VT(100.0);  // much more than 87.3
        VT exp_too_large = std::exp(v_too_large);

        auto test_case = TestingCase<vec>::getBuilder()
            // Randoms in normal range, but the .addCustom() below guarantees we hit the special/fallback cases
            .addDomain(CheckWithinDomains<UVT>{{{-100, 100}}, false, getDefaultTolerance<UVT>()})
            .addCustom({ {v_too_small}, exp_too_small })
            .addCustom({ {v_neg_edge}, exp_neg_edge })
            .addCustom({ {v_zero}, exp_zero })
            .addCustom({ {v_pos_edge}, exp_pos_edge })
            .addCustom({ {v_too_large}, exp_too_large })
            .setTrialCount(65536)
            .setTestSeed(TestSeed());

        test_unary<vec>(
            NAME_INFO(exp_u20_edge_cases),
            RESOLVE_OVERLOAD(std::exp),
            [](const vec& v) { return v.exp_u20(); },
            test_case
        );

        if constexpr (std::is_same_v<VT, float>) {
            // Near and below ln(FLT_MIN), results must not flush to zero, and
            // NaN must propagate. Also cover both ends of the exponent range
            // (2^-125 and 2^128 scaling). Mix the inputs in one vector so
            // lanes take different paths.
            const VT inputs[] = {
                VT(-86.64), VT(-86.8), VT(-86.99), VT(-87.0), VT(-87.2),
                VT(-87.5), VT(-88.0), VT(-90.0), VT(-100.0), VT(-103.9),
                VT(-110.0), -std::numeric_limits<VT>::infinity(),
                std::numeric_limits<VT>::quiet_NaN(), VT(-1.0), VT(0.5),
                VT(10.0), VT(88.0), VT(88.37), VT(88.5), VT(88.72)};
            constexpr size_t num_inputs = std::size(inputs);
            CACHE_ALIGN VT in[vec::size()];
            CACHE_ALIGN VT out[vec::size()];
            for (size_t base = 0; base < num_inputs; base += vec::size()) {
                for (const auto i : c10::irange(vec::size())) {
                    in[i] = inputs[(base + i) % num_inputs];
                }
                vec::loadu(in).exp_u20().store(out);
                for (const auto i : c10::irange(vec::size())) {
                    if (std::isnan(in[i])) {
                        EXPECT_TRUE(std::isnan(out[i])) << "x=" << in[i];
                        continue;
                    }
                    // Within 2 ulp; subnormals are 2^-149 apart.
                    const double expected = std::exp(static_cast<double>(in[i]));
                    const VT rounded = static_cast<VT>(expected);
                    const double ulp = std::max<double>(
                        std::nextafter(rounded, std::numeric_limits<VT>::infinity()) - rounded,
                        std::numeric_limits<VT>::denorm_min());
                    EXPECT_LE(std::abs(out[i] - expected), 2 * ulp) << "x=" << in[i];
                    // The tolerance alone would accept a flush to zero.
                    EXPECT_EQ(out[i] == 0, rounded == 0) << "x=" << in[i];
                }
            }
        }
    }
    TYPED_TEST(ErrorFunctions, Erf) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(erf),
            RESOLVE_OVERLOAD(std::erf),
            [](const vec& v) { return v.erf(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(ErrorFunctions, Erfc) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(erfc),
            RESOLVE_OVERLOAD(std::erfc),
            [](const vec& v) { return v.erfc(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(ErrorFunctions, Erfinv) {
        using vec = TypeParam;
        test_unary<vec>(
            NAME_INFO(erfinv),
            RESOLVE_OVERLOAD(calc_erfinv),
            [](const vec& v) { return v.erfinv(); },
            createDefaultUnaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(Nan, IsNan) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT test_vals[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_vals[vec::size()];
        auto vals = 1 << (vec::size());
        for (const auto val : c10::irange(vals)) {
          for (int i = 0; i < vec::size(); ++i) {
            if (val & (1 << i)) {
              test_vals[i] = std::numeric_limits<VT>::quiet_NaN();
              // All bits are set to 1 if true, otherwise 0.
              // same rule as at::Vectorized<T>::binary_pred.
              std::memset(static_cast<void*>(&expected_vals[i]), 0xFF, sizeof(VT));
            } else {
              test_vals[i] = (VT)0.123;
              std::memset(static_cast<void*>(&expected_vals[i]), 0, sizeof(VT));
            }
          }
          vec actual = vec::loadu(test_vals).isnan();
          vec expected = vec::loadu(expected_vals);
          AssertVectorized<vec>(NAME_INFO(isnan), expected, actual).check();
        }
    }
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || defined(_M_X64)
    TYPED_TEST(Nan, OrNanIf) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT test_vals[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT select_vals[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT actual_vals[vec::size()];
        const VT specials[] = {
            (VT)1.5,
            -(VT)0.0,
            std::numeric_limits<VT>::infinity(),
            -std::numeric_limits<VT>::infinity(),
            std::numeric_limits<VT>::quiet_NaN(),
            std::numeric_limits<VT>::denorm_min(),
            -std::numeric_limits<VT>::max(),
        };
        constexpr int num_specials = sizeof(specials) / sizeof(specials[0]);
        // The mask comes from a comparison so that on SVE it is a predicate.
        auto vals = 1 << (vec::size());
        for (const auto val : c10::irange(vals)) {
          for (int i = 0; i < vec::size(); ++i) {
            test_vals[i] = specials[(i + val) % num_specials];
            select_vals[i] = (val & (1 << i)) ? (VT)1 : (VT)0;
          }
          const auto mask = vec::loadu(select_vals) != vec((VT)0);
          vec::loadu(test_vals).or_nan_if(mask).store(actual_vals);
          for (int i = 0; i < vec::size(); ++i) {
            CACHE_ALIGN VT expected_val = test_vals[i];
            if (val & (1 << i)) {
              std::memset(static_cast<void*>(&expected_val), 0xFF, sizeof(VT));
            }
            ASSERT_EQ(
                0, std::memcmp(&expected_val, &actual_vals[i], sizeof(VT)))
                << "or_nan_if, mask: " << val << ", lane: " << i
                << ", input: " << test_vals[i] << ", got: " << actual_vals[i];
          }
        }
    }
#endif
#if !defined(CPU_CAPABILITY_SVE256) && !defined(CPU_CAPABILITY_SVE128) && \
    !defined(CPU_CAPABILITY_VSX) && !defined(CPU_CAPABILITY_ZVECTOR)
    TYPED_TEST(Nan, ReduceMax) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT test_vals[vec::size()];
        // Every NaN placement, with the finite maximum rotated across lanes: an
        // x86 max instruction returns its second operand for NaN, which can
        // displace the true maximum rather than merely drop the NaN. All lanes
        // are negative so that a zero-seeded reduction is caught too.
        auto vals = 1 << (vec::size());
        for (const auto val : c10::irange(vals)) {
          VT expected = -std::numeric_limits<VT>::infinity();
          bool has_nan = false;
          for (int i = 0; i < vec::size(); ++i) {
            if (val & (1 << i)) {
              test_vals[i] = std::numeric_limits<VT>::quiet_NaN();
              has_nan = true;
            } else {
              test_vals[i] = -(VT)((i + val) % vec::size() + 1);
              expected = std::max(expected, test_vals[i]);
            }
          }
          VT actual = vec::loadu(test_vals).reduce_max();
          if (has_nan) {
            ASSERT_TRUE(std::isnan(actual))
                << "reduce_max dropped a NaN, NaN mask: " << val
                << ", got: " << actual;
          } else {
            ASSERT_EQ(expected, actual) << "reduce_max, NaN mask: " << val;
          }
        }
    }
#endif
    TEST(NanFloat16, IsNan) {
      for (unsigned int ii = 0; ii < 0xFFFF; ++ii) {
        c10::Half val(ii, c10::Half::from_bits());
        bool expected = std::isnan(val);
        CACHE_ALIGN c10::Half actual_vals[vHalf::size()];
        vHalf(val).isnan().store(actual_vals);
        for (auto actual_val : actual_vals) {
          EXPECT_EQ(expected, c10::bit_cast<uint16_t>(actual_val) != 0) << "fp16 isnan failure for bit pattern " << std::hex << ii << std::dec;
        }
      }
    }
#if defined(CPU_CAPABILITY_SVE256) && defined(__ARM_FEATURE_BF16)
    TEST(NanBfloat16, IsNan) {
      for (unsigned int ii = 0; ii < 0xFFFF; ++ii) {
        c10::BFloat16 val(ii, c10::BFloat16::from_bits());
        bool expected = std::isnan(val);
        CACHE_ALIGN c10::BFloat16 actual_vals[at::vec::CPU_CAPABILITY::Vectorized<c10::BFloat16>::size()];
        at::vec::CPU_CAPABILITY::Vectorized<c10::BFloat16>(
            at::vec::CPU_CAPABILITY::Vectorized<c10::BFloat16>(val).isnan())
            .store(actual_vals);
        for (int jj = 0; jj < at::vec::CPU_CAPABILITY::Vectorized<c10::BFloat16>::size(); ++jj) {
          EXPECT_EQ(expected, c10::bit_cast<uint16_t>(actual_vals[jj]) != 0) << "bf16 isnan failure for bit pattern " << std::hex << ii << std::dec;
        }
      }
    }
#endif
    TYPED_TEST(LGamma, LGamma) {
        using vec = TypeParam;
        using UVT = UvalueType<vec>;
        UVT tolerance = getDefaultTolerance<UVT>();
        // double: 2e+305  float: 4e+36 (https://sleef.org/purec.xhtml#eg)
        UVT maxCorrect = std::is_same_v<UVT, float> ? (UVT)4e+36 : (UVT)2e+305;
        TestingCase<vec> testCase = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<UVT>{ { {(UVT)-100, (UVT)0}}, true, tolerance})
            .addDomain(CheckWithinDomains<UVT>{ { {(UVT)0, (UVT)1000 }}, true, tolerance})
            .addDomain(CheckWithinDomains<UVT>{ { {(UVT)1000, maxCorrect }}, true, tolerance})
            .setTestSeed(TestSeed());
        test_unary<vec>(
            NAME_INFO(lgamma),
            RESOLVE_OVERLOAD(std::lgamma),
            [](vec v) { return v.lgamma(); },
            testCase);
    }
    TYPED_TEST(InverseTrigonometricReal, ATan2) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(atan2),
            RESOLVE_OVERLOAD(std::atan2),
            [](const auto& v0, const auto& v1) {
              return vec(v0).atan2(v1);
            },
            createDefaultBinaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(Pow, Pow) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(pow),
            RESOLVE_OVERLOAD(std::pow),
            [](const auto& v0, const auto& v1) { return vec(v0).pow(v1); },
            createDefaultBinaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(RealTests, Hypot) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(hypot),
            RESOLVE_OVERLOAD(std::hypot),
            [](const auto& v0, const auto& v1) { return vec(v0).hypot(v1); },
            createDefaultBinaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(RealTests, NextAfter) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(nextafter),
            RESOLVE_OVERLOAD(std::nextafter),
            [](const auto& v0, const auto& v1) { return vec(v0).nextafter(v1); },
            createDefaultBinaryTestCase<vec>(TestSeed(), false, true));
    }
    TYPED_TEST(Interleave, Interleave) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr auto N = vec::size() * 2LL;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT vals[N];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT interleaved[N];
        auto seed = TestSeed();
        ValueGen<VT> generator(seed);
        for (VT& v : vals) {
            v = generator.get();
        }
        copy_interleave(vals, interleaved);
        auto a = vec::loadu(vals);
        auto b = vec::loadu(vals + vec::size());
        auto cc = interleave2(a, b);
        AssertVectorized<vec>(NAME_INFO(Interleave FirstHalf), std::get<0>(cc), vec::loadu(interleaved)).check(true);
        AssertVectorized<vec>(NAME_INFO(Interleave SecondHalf), std::get<1>(cc), vec::loadu(interleaved + vec::size())).check(true);
    }
    TYPED_TEST(Interleave, DeInterleave) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr auto N = vec::size() * 2LL;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT vals[N];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT interleaved[N];
        auto seed = TestSeed();
        ValueGen<VT> generator(seed);
        for (VT& v : vals) {
            v = generator.get();
        }
        copy_interleave(vals, interleaved);
        // test interleaved with vals this time
        auto a = vec::loadu(interleaved);
        auto b = vec::loadu(interleaved + vec::size());
        auto cc = deinterleave2(a, b);
        AssertVectorized<vec>(NAME_INFO(DeInterleave FirstHalf), std::get<0>(cc), vec::loadu(vals)).check(true);
        AssertVectorized<vec>(NAME_INFO(DeInterleave SecondHalf), std::get<1>(cc), vec::loadu(vals + vec::size())).check(true);
    }
    TYPED_TEST(Arithmetic, Plus) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(plus),
            std::plus<VT>(),
            [](const auto& v0, const auto& v1) -> vec {
                return v0 + v1;
            },
            createDefaultBinaryTestCase<vec>(TestSeed()),
                RESOLVE_OVERLOAD(filter_add_overflow));
    }
    TYPED_TEST(Arithmetic, Minus) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(minus),
            std::minus<VT>(),
            [](const auto& v0, const auto& v1) -> vec {
                return v0 - v1;
            },
            createDefaultBinaryTestCase<vec>(TestSeed()),
                RESOLVE_OVERLOAD(filter_sub_overflow));
    }
    TYPED_TEST(Arithmetic, Multiplication) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(mult),
            RESOLVE_OVERLOAD(local_multiply),
            [](const auto& v0, const auto& v1) { return v0 * v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), false, true),
            RESOLVE_OVERLOAD(filter_mult_overflow));
    }
    TYPED_TEST(Arithmetic, Division) {
        using vec = TypeParam;
        TestSeed seed;
        test_binary<vec>(
            NAME_INFO(division),
            RESOLVE_OVERLOAD(local_division),
            [](const auto& v0, const auto& v1) { return v0 / v1; },
            createDefaultBinaryTestCase<vec>(seed),
            RESOLVE_OVERLOAD(filter_div_ub));
    }
    TYPED_TEST(Bitwise, BitAnd) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(bit_and),
            RESOLVE_OVERLOAD(local_and),
            [](const auto& v0, const auto& v1) { return v0 & v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Bitwise, BitOr) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(bit_or),
            RESOLVE_OVERLOAD(local_or),
            [](const auto& v0, const auto& v1) { return v0 | v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Bitwise, BitXor) {
        using vec = TypeParam;
        test_binary<vec>(
            NAME_INFO(bit_xor),
            RESOLVE_OVERLOAD(local_xor),
            [](const auto& v0, const auto& v1) { return v0 ^ v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, Equal) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(== ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::equal_to<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 == v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, NotEqual) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(!= ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::not_equal_to<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 != v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, Greater) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(> ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::greater<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 > v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, Less) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(< ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::less<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 < v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, GreaterEqual) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(>= ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::greater_equal<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 >= v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(Comparison, LessEqual) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(<= ),
            [](const VT& v1, const VT& v2) {return func_cmp(std::less_equal<VT>(), v1, v2); },
            [](const vec& v0, const vec& v1) { return v0 <= v1; },
            createDefaultBinaryTestCase<vec>(TestSeed(), true));
    }
    TYPED_TEST(MinMax, Minimum) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(minimum),
            minimum<VT>,
            [](const auto& v0, const auto& v1) {
                return minimum(v0, v1);
            },
            createDefaultBinaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(MinMax, Maximum) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(maximum),
            maximum<VT>,
            [](const auto& v0, const auto& v1) {
                return maximum(v0, v1);
            },
            createDefaultBinaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(MinMax, ClampMin) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(clamp min),
            clamp_min<VT>,
            [](const auto& v0, const auto& v1) {
                return clamp_min(v0, v1);
            },
            createDefaultBinaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(MinMax, ClampMax) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_binary<vec>(
            NAME_INFO(clamp max),
            clamp_max<VT>,
            [](const auto& v0, const auto& v1) {
                return clamp_max(v0, v1);
            },
            createDefaultBinaryTestCase<vec>(TestSeed()));
    }
    TYPED_TEST(MinMax, Clamp) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        test_ternary<vec>(
            NAME_INFO(clamp), clamp<VT>,
            [](const vec& v0, const vec& v1, const vec& v2) {
                return clamp(v0, v1, v2);
            },
            createDefaultTernaryTestCase<vec>(TestSeed()),
                RESOLVE_OVERLOAD(filter_clamp));
    }
    TYPED_TEST(MinMax, ClampVecN) {
        using VT = ValueType<TypeParam>;
        using vec = at::vec::VectorizedN<VT, 1>;
        test_ternary<vec>(
            NAME_INFO(clamp), clamp<VT>,
            [](const vec& v0, const vec& v1, const vec& v2) {
                return clamp(v0, v1, v2);
            },
            createDefaultTernaryTestCase<vec>(TestSeed()),
                RESOLVE_OVERLOAD(filter_clamp));
    }
    // Lane masks to test: all of them for up to 16 lanes. For more (2^32 masks
    // for 32 lanes would take hours), all-false, all-true, alternating, each
    // lane alone true or false, and fixed pseudo-random masks.
    std::vector<uint64_t> test_masks(int lanes) {
        const uint64_t all = lanes >= 64 ? ~0ULL : (1ULL << lanes) - 1;
        std::vector<uint64_t> masks;
        if (lanes <= 16) {
            for (uint64_t m = 0; m <= all; m++) {
                masks.push_back(m);
            }
            return masks;
        }
        masks = {0, all, all & 0x5555555555555555ULL, all & 0xAAAAAAAAAAAAAAAAULL};
        for (const auto i : c10::irange(lanes)) {
            masks.push_back(1ULL << i);
            masks.push_back(all & ~(1ULL << i));
        }
        std::mt19937_64 gen(0);
        for ([[maybe_unused]] const auto i : c10::irange(1000)) {
            masks.push_back(gen() & all);
        }
        return masks;
    }
    TYPED_TEST(BitwiseFloatsAdditional, ZeroMask) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT test_vals[vec::size()];
        static_assert(vec::size() <= 32, "masks are compared in 32 bits");
        for (const auto mask : test_masks(vec::size())) {
            // Compared in 32 bits: GCC 13.3 miscompiles the zero extension of
            // AVX-512 masks to 64 bits here (a 16-bit spill reloaded whole).
            const auto expected = static_cast<uint32_t>(mask);
            // generate test_val based on expected
            for (int i = 0; i < vec::size(); ++i)
            {
                if (expected & (1UL << i)) {
                    test_vals[i] = (VT)0;
                }
                else {
                    test_vals[i] = (VT)0.897;
                }
            }
            // zero_mask returns an int, whose sign bit is the mask of lane 31
            // for 32 lanes (Half and BFloat16 on AVX-512).
            uint32_t actual = vec::loadu(test_vals).zero_mask();
            ASSERT_EQ(expected, actual) << "Failure Details:\n"
                << std::hex << "Expected:\n#\t" << expected
                << "\nActual:\n#\t" << actual;
        }
    }
    TYPED_TEST(BitwiseFloatsAdditional, Convert) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        using IntVT = at::vec::int_same_size_t<VT>;

        // verify float to int
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT input1[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN IntVT expected_vals1[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN IntVT actual_vals1[vec::size()];
        for (int64_t i = 0; i < vec::size(); i++) {
            input1[i] = (VT)i * (VT)2.1 + (VT)0.5;
            expected_vals1[i] = static_cast<IntVT>(input1[i]);
        }
        at::vec::convert(input1, actual_vals1, vec::size());
        auto expected1 = VecType<IntVT>::loadu(expected_vals1);
        auto actual1 = VecType<IntVT>::loadu(actual_vals1);
        if (AssertVectorized<VecType<IntVT>>(NAME_INFO(test_convert_to_int), expected1, actual1).check()) {
          return;
        }

        // verify int to float
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN IntVT input2[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_vals2[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT actual_vals2[vec::size()];
        for (int64_t i = 0; i < vec::size(); i++) {
            input2[i] = (IntVT)i * (IntVT)2 + (IntVT)1;
            expected_vals2[i] = (VT)input2[i];
        }
        at::vec::convert(input2, actual_vals2, vec::size());
        auto expected2 = vec::loadu(expected_vals2);
        auto actual2 = vec::loadu(actual_vals2);
        AssertVectorized<vec>(NAME_INFO(test_convert_to_float), expected2, actual2).check();
    }
    TYPED_TEST(BitwiseFloatsAdditional, Fmadd) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;

        auto test_case = TestingCase<vec>::getBuilder()
          .addDomain(CheckWithinDomains<VT>{
              {{(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}},
              true, getDefaultTolerance<VT>()})
          .setTestSeed(TestSeed());

        test_ternary<vec>(
            NAME_INFO(fmadd), RESOLVE_OVERLOAD(local_fmadd),
            [](const vec& v0, const vec& v1, const vec& v2) {
                return at::vec::fmadd(v0, v1, v2);
            },
            test_case,
            RESOLVE_OVERLOAD(filter_fmadd));
    }
    TYPED_TEST(BitwiseFloatsAdditional, Fmsub) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;

        auto test_case = TestingCase<vec>::getBuilder()
          .addDomain(CheckWithinDomains<VT>{
              {{(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}},
              true, getDefaultTolerance<VT>()})
          .setTestSeed(TestSeed());

        test_ternary<vec>(
            NAME_INFO(fmsub), RESOLVE_OVERLOAD(local_fmsub),
            [](const vec& v0, const vec& v1, const vec& v2) {
                return at::vec::fmsub(v0, v1, v2);
            },
            test_case,
            RESOLVE_OVERLOAD(filter_fmadd));
    }
    TYPED_TEST(BitwiseFloatsAdditional, FmaddVecN) {
        using VT = ValueType<TypeParam>;
        using vec = at::vec::VectorizedN<VT, 1>;

        auto test_case = TestingCase<vec>::getBuilder()
          .addDomain(CheckWithinDomains<VT>{
              {{(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}},
              true, getDefaultTolerance<VT>()})
          .setTestSeed(TestSeed());

        test_ternary<vec>(
            NAME_INFO(fmadd), RESOLVE_OVERLOAD(local_fmadd),
            [](const vec& v0, const vec& v1, const vec& v2) {
                return at::vec::fmadd(v0, v1, v2);
            },
            test_case,
            RESOLVE_OVERLOAD(filter_fmadd));
    }
#if defined(CPU_CAPABILITY_NEON)
    TEST(BitwiseFloatsAdditional, HalfToFloatFmadd) {
        using vec = vhalf;
        using VT = ValueType<vec>;

        auto test_case = TestingCase<vec>::getBuilder()
          .addDomain(CheckWithinDomains<VT>{
              {{(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}, {(VT)-1000, (VT)1000}},
              true, getDefaultTolerance<VT>()})
          .setTestSeed(TestSeed());

        test_ternary<vec>(
            NAME_INFO(half_to_float_fmadd), RESOLVE_OVERLOAD(local_fmadd),
            [](const vec& v0, const vec& v1, const vec& v2) {
              const auto [v2_float0, v2_float1] = convert_half_float(v2);
              const auto [result_float0, result_float1] = at::vec::fmadd(v0, v1, v2_float0, v2_float1);
              return convert_float_half(result_float0, result_float1);
            },
            test_case,
            RESOLVE_OVERLOAD(filter_fmadd));
    }
#endif
    // Returns false on a mismatch.
    template<typename vec, typename VT, int64_t mask>
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    bool test_blend(VT expected_val[vec::size()], VT a[vec::size()], VT b[vec::size()]) {
        // generate expected_val. This works around a compiler bug rather than
        // being the natural way to write it: GCC 13 to 15 miscompile this loop
        // on SVE256 for some constant masks (for 253, the vectorized loop's
        // predicate leaves lane 5 unset; see
        // https://gcc.gnu.org/bugzilla/show_bug.cgi?id=128913). Reading the
        // mask through a volatile makes it a run-time value, which GCC can't
        // fold into the loop.
        volatile int64_t mask_v = mask;
        int64_t m = mask_v;
        for (int64_t i = 0; i < vec::size(); i++) {
            expected_val[i] = (m & 0x01) ? b[i] : a[i];
            m = m >> 1;
        }
        // test with blend
        auto vec_a = vec::loadu(a);
        auto vec_b = vec::loadu(b);
        auto expected = vec::loadu(expected_val);
        auto actual = vec::template blend<mask>(vec_a, vec_b);
        auto mask_str = std::string("\nblend mask: ") + std::to_string(mask);
        return !AssertVectorized<vec>(std::string(NAME_INFO(test_blend)) + mask_str, expected, actual).check();
    }
    template<typename vec, typename VT, int64_t... masks>
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    void test_blend_masks(std::integer_sequence<int64_t, masks...>, VT expected_val[vec::size()], VT a[vec::size()], VT b[vec::size()]) {
        // Stops at the first mismatch.
        (test_blend<vec, VT, masks>(expected_val, a, b) && ...);
    }
    template<typename vec, typename VT>
    std::enable_if_t<!is_complex<VT>::value, bool>
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    test_blendv(VT expected_val[vec::size()], VT a[vec::size()], VT b[vec::size()], VT mask[vec::size()]) {
        using bit_rep = BitType<VT>;
        // generate expected_val
        for (int64_t i = 0; i < vec::size(); i++) {
            bit_rep hex_mask = 0;
            hex_mask=c10::bit_cast<bit_rep>(mask[i]);
            expected_val[i] = (hex_mask & 0x01) ? b[i] : a[i];
        }
        // test with blendv
        auto vec_a = vec::loadu(a);
        auto vec_b = vec::loadu(b);
        auto vec_m = vec::loadu(mask);
        auto expected = vec::loadu(expected_val);
        auto actual = vec::blendv(vec_a, vec_b, vec_m);
        auto mask_str = std::string("\nblendv mask: ");
        for (int64_t i = 0; i < vec::size(); i++) {
            mask_str += std::to_string(mask[i]) + " ";
        }
        if (AssertVectorized<vec>(std::string(NAME_INFO(test_blendv)) + mask_str, expected, actual).check()) {
            return false;
        }
        return true;
    }
    template<typename T, int N>
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    void blend_init(T(&a)[N], T(&b)[N]) {
        a[0] = (T)1.0;
        b[0] = a[0] + (T)N;
        for (const auto i : c10::irange(1, N)) {
            a[i] = a[i - 1] + (T)(1.0);
            b[i] = b[i - 1] + (T)(1.0);
        }
    }
    TYPED_TEST(BitwiseFloatsAdditional, Blendv) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT a[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT b[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT mask[vec::size()] = {0};
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_val[vec::size()];
        blend_init(a, b);
        for (const auto m : test_masks(vec::size())) {
            for (const auto i : c10::irange(vec::size())) {
                uint64_t hex_mask = (m >> i) & 1 ? 0xFFFFFFFFFFFFFFFF : 0;
                std::memcpy(&mask[i], &hex_mask, sizeof(VT));
            }
            if (!test_blendv<vec, VT>(expected_val, a, b, mask)) {
                return;
            }
        }
    }
    TYPED_TEST(BitwiseFloatsAdditional2, Blend) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT a[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT b[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_val[vec::size()];
        blend_init(a, b);
        if constexpr (vec::size() <= 8) {
            test_blend_masks<vec, VT>(std::make_integer_sequence<int64_t, 1 << vec::size()>{}, expected_val, a, b);
        } else {
            // blend takes its mask as a template argument, so each mask is a
            // separate instantiation: check representative masks rather than
            // all 2^16 (Blendv, whose mask is a run-time value, checks all).
            static_assert(vec::size() == 16);
            test_blend_masks<vec, VT>(
                std::integer_sequence<int64_t, 0x0000, 0xFFFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x0001, 0x8000, 0xFFFE, 0x7FFF>{},
                expected_val, a, b);
        }
    }
    template<typename vec, typename VT>
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    void test_set(VT expected_val[vec::size()], VT a[vec::size()], VT b[vec::size()], int64_t count){
        if (count < 0) return;
        //generate expected_val
        for (int64_t i = 0; i < vec::size(); i++) {
            expected_val[i] = (i < count) ? b[i] : a[i];
        }
        // test with set
        auto vec_a = vec::loadu(a);
        auto vec_b = vec::loadu(b);
        auto expected = vec::loadu(expected_val);
        auto actual = vec::set(vec_a, vec_b, count);

        auto count_str = std::string("\ncount: ") + std::to_string(count);
        if (AssertVectorized<vec>(std::string(NAME_INFO(test_set)) + count_str, expected, actual).check()) {
          return;
        }
        test_set<vec, VT>(expected_val, a, b, count - 1);
    }
    TYPED_TEST(BitwiseFloatsAdditional2, Set) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT a[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT b[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_val[vec::size()];
        blend_init(a, b);
        test_set<vec, VT>(expected_val, a, b, vec::size());
    }
    template<typename T>
    std::enable_if_t<!is_complex<T>::value, void>
    arange_init(T& base, T& step) {
        base = (T)5.0;
        step = (T)2.0;
    }
    template<typename T>
    std::enable_if_t<is_complex<T>::value, void>
    arange_init(T& base, T& step) {
       base = T(5.0, 5.0);
       step = T(2.0, 3.0);
    }
    TYPED_TEST(RangeFactories, Arange) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        using UVT = UvalueType<TypeParam>;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN VT expected_val[vec::size()];
        VT base, step;
        arange_init(base, step);
        for (int64_t i = 0; i < vec::size(); i++) {
            expected_val[i] = base + VT((UVT)i) * step;
        }
        auto expected = vec::loadu(expected_val);
        auto actual = vec::arange(base, step);
        AssertVectorized<vec>(NAME_INFO(test_arange), expected, actual).check();
    }
    TEST(ComplexTests, TestComplexFloatImagRealConj) {
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        float aa[] = { 1.5488e-28,2.5488e-28,3.5488e-28,4.5488e-28,5.5488e-28,6.5488e-28,7.5488e-28,8.5488e-28,
                       9.5488e-28,10.5488e-28,11.5488e-28,12.5488e-28,13.5488e-28,14.5488e-28,15.5488e-28,16.5488e-28};
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        float exp[] = { aa[0],0,aa[2],0,aa[4],0,aa[6],0,aa[8],0,aa[10],0,aa[12],0,aa[14],0 };
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        float exp3[] = { aa[1],0,aa[3],0,aa[5],0,aa[7],0,aa[9],0,aa[11],0,aa[13],0,aa[15],0 };
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        float exp4[] = { 1.5488e-28, -2.5488e-28,3.5488e-28,-4.5488e-28,
                         5.5488e-28,-6.5488e-28,7.5488e-28,-8.5488e-28,
                         9.5488e-28,-10.5488e-28,11.5488e-28,-12.5488e-28,
                         13.5488e-28,-14.5488e-28,15.5488e-28,-16.5488e-28 };
        auto a = vcomplex::loadu(aa);
        auto actual1 = a.real();
        auto actual3 = a.imag();
        auto actual4 = a.conj();
        auto expected1 = vcomplex::loadu(exp);
        auto expected3 = vcomplex::loadu(exp3);
        auto expected4 = vcomplex::loadu(exp4);
        AssertVectorized<vcomplex>(NAME_INFO(complex real), expected1, actual1).check();
        AssertVectorized<vcomplex>(NAME_INFO(complex imag), expected3, actual3).check();
        AssertVectorized<vcomplex>(NAME_INFO(complex conj), expected4, actual4).check();
    }
    TEST(ComplexTests, TestComplexConstructor) {
        auto actual1 = vcomplex(1.0);
        auto expected1 = vcomplex(Complex<float>(1.0));
        AssertVectorized<vcomplex>(NAME_INFO(complex constructor), expected1, actual1).check();
    }
    TYPED_TEST(QuantizationTests, Quantize) {
        using vec = TypeParam;
        using underlying = ValueType<vec>;
        constexpr int trials = 4000;
        // NOLINTNEXTLINE(bugprone-signed-char-misuse)
        constexpr int min_val = std::numeric_limits<underlying>::min();
        constexpr int max_val = std::numeric_limits<underlying>::max();
        constexpr int el_count = vfloat::size();
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN float unit_float_vec[el_count];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN underlying expected_qint_vals[vec::size()];
        typename vec::float_vec_return_type  float_ret;
        auto seed = TestSeed();
        //zero point
        ValueGen<int> generator_zp(min_val, max_val, seed);
        //scale
        ValueGen<float> generator_sc(1.f, 15.f, seed.add(1));
        //value
        float minv = static_cast<float>(static_cast<double>(min_val) * 2.0);
        float maxv = static_cast<float>(static_cast<double>(max_val) * 2.0);
        ValueGen<float> gen(minv, maxv, seed.add(2));
        for ([[maybe_unused]] const auto i : c10::irange(trials)) {
          float scale = generator_sc.get();
          float inv_scale = 1.0f / static_cast<float>(scale);
          auto zero_point_val = generator_zp.get();
          int index = 0;
          for (int j = 0; j < vec::float_num_vecs(); j++) {
            // generate vals
            for (auto& v : unit_float_vec) {
              v = gen.get();
              expected_qint_vals[index] =
                  quantize_val<underlying>(scale, zero_point_val, v);
              index++;
            }
            float_ret[j] = vfloat::loadu(unit_float_vec);
          }
          auto expected = vec::loadu(expected_qint_vals);
          auto actual =
              vec::quantize(float_ret, scale, zero_point_val, inv_scale);
          if (AssertVectorized<vec>(NAME_INFO(Quantize), expected, actual)
                  .check())
            return;
        } // trials;
    }
#if (defined(CPU_CAPABILITY_AVX2) ||  defined(CPU_CAPABILITY_AVX512))  && !defined(_MSC_VER)
    // This test case aims to test at::vec::QuantizeAvx512 and
    // at::vec::QuantizeAVX2 which do not support CPU_CAPABILITY_DEFAULT case
    TYPED_TEST(Quantization8BitWithTailTests, QuantizeTile) {
      using vec = TypeParam;
      using underlying = ValueType<vec>;
      constexpr int trials = 4000;
      // NOLINTNEXTLINE(bugprone-signed-char-misuse)
      constexpr int min_val = std::numeric_limits<underlying>::min();
      constexpr int max_val = std::numeric_limits<underlying>::max();
      constexpr int el_count = vfloat::size();
      // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
      CACHE_ALIGN float unit_float_vec[el_count];
      // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
      CACHE_ALIGN underlying expected_qint_vals[vec::size()];
      CACHE_ALIGN underlying actual_qint_vals[vec::size()];
      constexpr int tile_size = vec::size() - 1;
      typename vec::float_vec_return_type float_ret;
      auto seed = TestSeed();
      // zero point
      ValueGen<int> generator_zp(min_val, max_val, seed);
      // scale
      ValueGen<float> generator_sc(1.f, 15.f, seed.add(1));
      // value
      float minv = static_cast<float>(static_cast<double>(min_val) * 2.0);
      float maxv = static_cast<float>(static_cast<double>(max_val) * 2.0);
      ValueGen<float> gen(minv, maxv, seed.add(2));
      for ([[maybe_unused]] const auto i : c10::irange(trials)) {
        float scale = generator_sc.get();
        float inv_scale = 1.0f / static_cast<float>(scale);
        auto zero_point_val = generator_zp.get();
        int index = 0;
        for (int j = 0; j < vec::float_num_vecs(); j++) {
          // generate vals
          for (auto& v : unit_float_vec) {
            v = gen.get();
            expected_qint_vals[index] =
                quantize_val<underlying>(scale, zero_point_val, v);
            index++;
          }
          float_ret[j] = vfloat::loadu(unit_float_vec);
        }
#if defined(CPU_CAPABILITY_AVX512)
        at::vec::QuantizeAvx512(
            (float*)float_ret.data(),
            actual_qint_vals,
            tile_size,
            inv_scale,
            zero_point_val);
#endif
#if defined(CPU_CAPABILITY_AVX2)
        at::vec::QuantizeAvx2(
            (float*)float_ret.data(),
            actual_qint_vals,
            tile_size,
            inv_scale,
            zero_point_val);
#endif
        expected_qint_vals[tile_size] = 0;
        actual_qint_vals[tile_size] = 0;
        auto expected = vec::loadu(expected_qint_vals);
        auto actual = vec::loadu(actual_qint_vals);
        if (AssertVectorized<vec>(NAME_INFO(QuantizeTile), expected, actual)
                .check())
          return;
      } // trials;
    }
#endif
    TYPED_TEST(QuantizationTests, DeQuantize) {
        using vec = TypeParam;
        using underlying = ValueType<vec>;
        constexpr bool is_large = sizeof(underlying) > 1;
        constexpr int trials = is_large ? 4000 : std::numeric_limits<underlying>::max() / 2;
        constexpr int min_val = is_large ? -2190 : std::numeric_limits<underlying>::min();
        constexpr int max_val = is_large ? 2199 : std::numeric_limits<underlying>::max();
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN float unit_exp_vals[vfloat::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN underlying qint_vals[vec::size()];
#if  defined(CHECK_DEQUANT_WITH_LOW_PRECISION)
        std::cout << "Dequant will be tested with relative error " << 1.e-3f << std::endl;
#endif
        auto seed = TestSeed();
        ValueGen<int> generator(min_val, max_val, seed.add(1));
        //scale
        ValueGen<float> generator_sc(1.f, 15.f, seed.add(2));
        for ([[maybe_unused]] const auto i : c10::irange(trials)) {
          float scale = generator_sc.get();
          auto zero_point_val = generator.get();
          float scale_zp_premul = -(scale * static_cast<float>(zero_point_val));
          vfloat vf_scale = vfloat{scale};
          vfloat vf_zp = vfloat{static_cast<float>(zero_point_val)};
          vfloat vf_scale_zp = vfloat{scale_zp_premul};
          // generate vals
          for (auto& x : qint_vals) {
            x = generator.get();
          }
          // get expected
          int index = 0;
          auto qint_vec = vec::loadu(qint_vals);
          auto actual_float_ret =
              qint_vec.dequantize(vf_scale, vf_zp, vf_scale_zp);
          for (int j = 0; j < vec::float_num_vecs(); j++) {
            for (auto& v : unit_exp_vals) {
              v = dequantize_val(scale, zero_point_val, qint_vals[index]);
              index++;
            }
            vfloat expected = vfloat::loadu(unit_exp_vals);
            const auto& actual = actual_float_ret[j];
#if  defined(CHECK_DEQUANT_WITH_LOW_PRECISION)
                if (AssertVectorized<vfloat>(NAME_INFO(DeQuantize), seed, expected, actual).check(false, true, 1.e-3f)) return;
#else
                if (AssertVectorized<vfloat>(NAME_INFO(DeQuantize), seed, expected, actual).check()) return;
#endif
            }
        } // trials;
    }
    TYPED_TEST(QuantizationTests, ReQuantizeFromInt) {
        using vec = TypeParam;
        using underlying = ValueType<vec>;
        constexpr int trials = 4000;
        constexpr int min_val = -65535;
        constexpr int max_val = 65535;
        constexpr int el_count = vint::size();
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN c10::qint32 unit_int_vec[el_count];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN underlying expected_qint_vals[vec::size()];
        typename vec::int_vec_return_type  int_ret;
        auto seed = TestSeed();
        //zero point and value
        ValueGen<int32_t> generator(min_val, max_val, seed);
        //scale
        ValueGen<float> generator_sc(1.f, 15.f, seed.add(1));
        for ([[maybe_unused]] const auto i : c10::irange(trials)) {
          float multiplier = 1.f / (generator_sc.get());
          auto zero_point_val = generator.get();
          int index = 0;
          for (int j = 0; j < vec::float_num_vecs(); j++) {
            // generate vals
            for (auto& v : unit_int_vec) {
              v = c10::qint32(generator.get());
              expected_qint_vals[index] = requantize_from_int<underlying>(
                  multiplier, zero_point_val, v.val_);
              index++;
            }
            int_ret[j] = vqint::loadu(unit_int_vec);
          }
          auto expected = vec::loadu(expected_qint_vals);
          auto actual =
              vec::requantize_from_int(int_ret, multiplier, zero_point_val);
          if (AssertVectorized<vec>(
                  NAME_INFO(ReQuantizeFromInt), seed, expected, actual)
                  .check()) {
            return;
          }
        } // trials;
    }
    TYPED_TEST(QuantizationTests, WideningSubtract) {
        using vec = TypeParam;
        using underlying = ValueType<vec>;
        constexpr bool is_large = sizeof(underlying) > 1;
        constexpr int trials = is_large ? 4000 : std::numeric_limits<underlying>::max() / 2;
        // NOLINTNEXTLINE(bugprone-signed-char-misuse)
        constexpr int min_val = std::numeric_limits<underlying>::min();
        constexpr int max_val = std::numeric_limits<underlying>::max();
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN int32_t unit_exp_vals[vfloat::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN underlying qint_vals[vec::size()];
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        CACHE_ALIGN underlying qint_b[vec::size()];
        auto seed = TestSeed();
        ValueGen<underlying> generator(min_val, max_val, seed);
        for ([[maybe_unused]] const auto i : c10::irange(trials)) {
          // generate vals
          for (int j = 0; j < vec::size(); j++) {
            qint_vals[j] = generator.get();
            qint_b[j] = generator.get();
            if constexpr (std::is_same_v<underlying, int>) {
              // filter overflow cases
              filter_sub_overflow(qint_vals[j], qint_b[j]);
            }
          }
          int index = 0;
          auto qint_vec = vec::loadu(qint_vals);
          auto qint_vec_b = vec::loadu(qint_b);
          auto actual_int_ret = qint_vec.widening_subtract(qint_vec_b);
          for (int j = 0; j < vec::float_num_vecs(); j++) {
            for (auto& v : unit_exp_vals) {
              v = widening_subtract(qint_vals[index], qint_b[index]);
              index++;
            }
            auto expected = vqint::loadu(unit_exp_vals);
            const auto& actual = actual_int_ret[j];
            if (AssertVectorized<vqint>(
                    NAME_INFO(WideningSubtract), seed, expected, actual)
                    .check())
              return;
          }
        } // trials;
    }
    TYPED_TEST(QuantizationTests, Relu) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr VT min_val = std::numeric_limits<VT>::min();
        constexpr VT max_val = std::numeric_limits<VT>::max();
        constexpr VT fake_zp = sizeof(VT) > 1 ? static_cast<VT>(65535) : static_cast<VT>(47);
        auto test_case = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<VT>{ { DomainRange<VT>{min_val, max_val}, DomainRange<VT>{(VT)0, (VT)fake_zp}} })
            .setTestSeed(TestSeed());
        test_binary<vec>(
            NAME_INFO(relu),
            RESOLVE_OVERLOAD(relu),
            [](const vec& v0, const vec& v1) {
                return v0.relu(v1);
            },
            test_case);
    }
    TYPED_TEST(QuantizationTests, Relu6) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr VT min_val = std::numeric_limits<VT>::min();
        constexpr VT max_val = std::numeric_limits<VT>::max();
        constexpr VT fake_zp = sizeof(VT) > 1 ? static_cast<VT>(65535) : static_cast<VT>(47);
        constexpr VT temp = sizeof(VT) > 1 ? static_cast<VT>(12345) : static_cast<VT>(32);
        constexpr VT fake_qsix = fake_zp + temp;
        auto test_case = TestingCase<vec>::getBuilder()
            .addDomain(CheckWithinDomains<VT>{
                {
                    DomainRange<VT>{min_val, max_val},
                        DomainRange<VT>{(VT)0, (VT)fake_zp},
                        DomainRange<VT>{(VT)fake_zp, (VT)fake_qsix}
                }})
            .setTestSeed(TestSeed());
        test_ternary<vec>(
            NAME_INFO(relu6),
            RESOLVE_OVERLOAD(relu6),
            [](/*const*/ vec& v0, const vec& v1, const vec& v2) {
                return  v0.relu6(v1, v2);
            },
            test_case);
    }
#ifndef _WIN32
    TYPED_TEST(Quantization8BitTests, Transpose) {
        using VT = ValueType<TypeParam>;
        constexpr auto M = 4;
        constexpr auto N = 64;
        constexpr auto L = M * N;
        constexpr auto ld_src = N;
        constexpr auto ld_dst = M;
        CACHE_ALIGN VT x[L];
        CACHE_ALIGN VT y[L];
        CACHE_ALIGN VT ref[L];
        auto seed = TestSeed();
        ValueGen<VT> generator(VT(-100), VT(100), seed);
        for (const auto i : c10::irange(L)) {
          x[i] = generator.get();
        }
        at::native::utils::transpose<uint8_t>(
            M, N,
            reinterpret_cast<uint8_t*>(x), ld_src,
            reinterpret_cast<uint8_t*>(y), ld_dst);
        for (int64_t j = 0; j < N; j++) {
          for (int64_t i = 0; i < M; i++) {
            ref[j * ld_dst + i] = c10::load(&(x[i * ld_src + j]));
          }
        }
        for (const auto i : c10::irange(L)) {
          ASSERT_EQ(y[i], ref[i])
              << "Failure Details:\nTest Seed to reproduce: " << seed;
        }
    }
#endif
#if defined(CPU_CAPABILITY_AVX512)
    TYPED_TEST(Quantization8BitTests, PackVNNI4) {
        using VT = ValueType<TypeParam>;
        constexpr auto K = 8;
        constexpr auto N = 128;
        constexpr auto L = K * N;
        constexpr auto ld_src = N;
        CACHE_ALIGN VT x[L];
        CACHE_ALIGN VT y[L];
        CACHE_ALIGN VT ref[L];
        auto seed = TestSeed();
        ValueGen<VT> generator(VT(-100), VT(100), seed);
        for (const auto i : c10::irange(L)) {
          x[i] = generator.get();
        }
        at::vec::pack_vnni4(x, y, ld_src, K, N);
        int64_t _K = K / 4;
        for (int64_t k = 0; k < _K; k++) {
          for(int64_t n = 0; n < N; n++) {
            for(int64_t l = 0; l < 4; l++) {
              ref[k * N * 4 + n * 4 + l] =
                  c10::load(&(x[k * ld_src * 4 + l * ld_src + n]));
            }
          }
        }
        for (const auto i : c10::irange(L)) {
          ASSERT_EQ(y[i], ref[i])
              << "Failure Details:\nTest Seed to reproduce: " << seed;
        }
    }
#endif
#if defined(CPU_CAPABILITY_AVX512)
    TYPED_TEST(Quantization8BitTests, TransposePackVNNI4) {
        using VT = ValueType<TypeParam>;
        constexpr auto K = 197;
        constexpr auto N = 64;
        constexpr auto L = K * N;
        constexpr auto ld_src = N;
        constexpr auto ld_dst = K * 4;
        CACHE_ALIGN VT x[L];
        CACHE_ALIGN VT y[L];
        CACHE_ALIGN VT ref[L];
        auto seed = TestSeed();
        ValueGen<VT> generator(VT(-100), VT(100), seed);
        for (const auto i : c10::irange(L)) {
          x[i] = generator.get();
        }
        at::vec::transpose_pack_vnni4(x, y, ld_src, K, N);
        int64_t _N = N / 4;
        for (int64_t k = 0; k < K; k++) {
          for(int64_t n = 0; n < _N; n++) {
            for(int64_t l = 0; l < 4; l++) {
              ref[n * ld_dst + k * 4 + l] =
                  c10::load(&(x[k * ld_src + n * 4 + l]));
            }
          }
        }
        for (const auto i : c10::irange(L)) {
          ASSERT_EQ(y[i], ref[i])
              << "Failure Details:\nTest Seed to reproduce: " << seed;
        }
    }
#endif
    TYPED_TEST(FunctionalTests, Map) {
        using vec = TypeParam;
        using VT = ValueType<TypeParam>;
        constexpr auto R = 2LL; // residual
        constexpr auto N = vec::size() + R;
        CACHE_ALIGN VT x1[N];
        CACHE_ALIGN VT x2[N];
        CACHE_ALIGN VT x3[N];
        CACHE_ALIGN VT x4[N];
        CACHE_ALIGN VT y[N];
        CACHE_ALIGN VT ref_y[N];
        auto seed = TestSeed();
        ValueGen<VT> generator(VT(-100), VT(100), seed);
        for (const auto i : c10::irange(N)) {
          x1[i] = generator.get();
          x2[i] = generator.get();
          x3[i] = generator.get();
          x4[i] = generator.get();
        }
        auto cmp = [&](VT* y, VT* ref_y) {
          AssertVectorized<vec>(NAME_INFO(Map), vec::loadu(y), vec::loadu(ref_y)).check(true);
          AssertVectorized<vec>(NAME_INFO(Map), vec::loadu(y + vec::size(), R), vec::loadu(ref_y + vec::size(), R)).check(true);
        };
        // test map: y = x1
        at::vec::map<VT>([](vec x) { return x; }, y, x1, N);
        for (const auto i : c10::irange(N)) { ref_y[i] = x1[i]; }
        cmp(y, ref_y);
        // test map2: y = x1 + x2
        at::vec::map2<VT>([](vec x1, vec x2) { return x1 + x2; }, y, x1, x2, N);
        for (const auto i : c10::irange(N)) { ref_y[i] = x1[i] + x2[i]; }
        cmp(y, ref_y);
        // test map3: y = x1 + x2 + x3
        at::vec::map3<VT>([](vec x1, vec x2, vec x3) { return x1 + x2 + x3; }, y, x1, x2, x3, N);
        for (const auto i : c10::irange(N)) { ref_y[i] = x1[i] + x2[i] + x3[i]; }
        cmp(y, ref_y);
        // test map4: y = x1 + x2 + x3 + x4
        at::vec::map4<VT>([](vec x1, vec x2, vec x3, vec x4) { return x1 + x2 + x3 + x4; }, y, x1, x2, x3, x4, N);
        for (const auto i : c10::irange(N)) { ref_y[i] = x1[i] + x2[i] + x3[i] + x4[i]; }
        cmp(y, ref_y);
    }
      TYPED_TEST(FunctionalTestsReducedFloat, Reduce) {
      using vec = TypeParam;
      // Can't use ValueType<TypeParam> here:
      // Vectorized<BFloat16>::value_type returns uint16_t on AVX2/AVX512
      using VT = UholdType<TypeParam>;
      using RT = float; // reference
      constexpr auto R = 2LL; // residual
      constexpr auto N = vec::size() * 2 + R;
      CACHE_ALIGN RT x_f1[N];
      CACHE_ALIGN RT x_f2[N];
      CACHE_ALIGN RT x_f3[N];
      CACHE_ALIGN VT x_b1[N];
      CACHE_ALIGN VT x_b2[N];
      CACHE_ALIGN VT x_b3[N];
      auto seed = TestSeed();
      ValueGen<RT> generator(RT(-1), RT(1), seed);
      // The reduced float reductions compute in float, so build the reference
      // from the rounded inputs; otherwise the input rounding error summed over
      // N terms can exceed the tolerance when the result cancels to near zero.
      for (const auto i : c10::irange(N)) {
        x_b1[i] = VT(generator.get());
        x_b2[i] = VT(generator.get());
        x_b3[i] = VT(generator.get());
        x_f1[i] = RT(x_b1[i]);
        x_f2[i] = RT(x_b2[i]);
        x_f3[i] = RT(x_b3[i]);
      }
      float atol = 0.01f;
      float rtol = 0.01f;
      auto cmp = [=](RT ref, VT val) { return std::abs(ref - val) <= atol + rtol * std::abs(val); };
      auto sum = [](auto& x, auto& y) { return x + y; };
      auto max = [](auto& x, auto& y) { return at::vec::maximum(x, y); };
      // ReduceAll
      for (int64_t len = 1; len <= N; len++) {
        auto y1 = at::vec::reduce_all<RT>(sum, x_f1, len);
        auto y2 = at::vec::reduce_all<VT>(sum, x_b1, len);
        ASSERT_TRUE(cmp(y1, y2)) << "Failure Details:\nTest Seed to reproduce: " << seed
            << "\nreduce_all, Length: " << len << "; fp32: " << y1 << "; bf16: " << RT(y2);
      }
      // Reduce2All
      for (int64_t len = 1; len <= N; len++) {
        auto y1 = at::vec::reduce2_all<RT>(sum, max, x_f1, len);
        auto y2 = at::vec::reduce2_all<VT>(sum, max, x_b1, len);
        ASSERT_TRUE(cmp(y1.first, y2.first) && cmp(y1.second, y2.second)) << "Failure Details:\nTest Seed to reproduce: " << seed
            << "\nreduce2_all, Length: " << len << "; fp32(fun1): " << y1.first << "; bf16(fun1): " << RT(y2.first)
            << "; fp32(fun2): " << y1.second << "; bf16(fun2): " << y2.second;
      }
      // MapReduceAll
      for (int64_t len = 1; len <= N; len++) {
        auto y1 = at::vec::map_reduce_all<RT>([](auto x) { return x - x.exp(); }, sum, x_f1, len);
        auto y2 = at::vec::map_reduce_all<VT>([](auto x) { return x - x.exp(); }, sum, x_b1, len);
        ASSERT_TRUE(cmp(y1, y2)) << "Failure Details:\nTest Seed to reproduce: " << seed
            << "\nmap_reduce_all, Length: " << len << "; fp32: " << y1 << "; bf16: " << RT(y2);
      }
      // Map2ReduceAll
      for (int64_t len = 1; len <= N; len++) {
        auto y1 = at::vec::map2_reduce_all<RT>([](auto x, auto y) { return x * y; }, sum, x_f1, x_f2, len);
        auto y2 = at::vec::map2_reduce_all<VT>([](auto x, auto y) { return x * y; }, sum, x_b1, x_b2, len);
        ASSERT_TRUE(cmp(y1, y2)) << "Failure Details:\nTest Seed to reproduce: " << seed
            << "\nmap2_reduce_all, Length: " << len << "; fp32: " << y1 << "; bf16: " << RT(y2);
      }
      // Map3ReduceAll
      for (int64_t len = 1; len <= N; len++) {
        auto y1 = at::vec::map3_reduce_all<RT>([](auto x, auto y, auto z) { return x * y + z; }, sum, x_f1, x_f2, x_f3, len);
        auto y2 = at::vec::map3_reduce_all<VT>([](auto x, auto y, auto z) { return x * y + z; }, sum, x_b1, x_b2, x_b3, len);
        ASSERT_TRUE(cmp(y1, y2)) << "Failure Details:\nTest Seed to reproduce: " << seed
            << "\nmap3_reduce_all, Length: " << len << "; fp32: " << y1 << "; bf16: " << RT(y2);
      }
    }
    TYPED_TEST(FunctionalTestsReducedFloat, Map) {
      using vec = TypeParam;
      using VT = UholdType<TypeParam>;
      using RT = float; // reference
      constexpr auto R = 2LL; // residual
      constexpr auto N = vec::size() * 2 + R;
      CACHE_ALIGN RT x_f1[N];
      CACHE_ALIGN RT x_f2[N];
      CACHE_ALIGN RT x_f3[N];
      CACHE_ALIGN RT x_f4[N];
      CACHE_ALIGN VT x_b1[N];
      CACHE_ALIGN VT x_b2[N];
      CACHE_ALIGN VT x_b3[N];
      CACHE_ALIGN VT x_b4[N];
      CACHE_ALIGN RT y_f[N];
      CACHE_ALIGN VT y_b[N];
      auto seed = TestSeed();
      ValueGen<RT> generator(RT(-1), RT(1), seed);
      for (const auto i : c10::irange(N)) {
        x_f1[i] = generator.get();
        x_f2[i] = generator.get();
        x_f3[i] = generator.get();
        x_f4[i] = generator.get();
        x_b1[i] = VT(x_f1[i]);
        x_b2[i] = VT(x_f2[i]);
        x_b3[i] = VT(x_f3[i]);
        x_b4[i] = VT(x_f4[i]);
      }
      float atol = 0.01f;
      float rtol = 0.01f;
      auto cmp = [=](RT ref, VT val) { return std::abs(ref - val) <= atol + rtol * std::abs(val); };
      // Map
      for (int64_t len = 1; len <= N; len++) {
        at::vec::map<RT>([](auto x) { return x; }, y_f, x_f1, len);
        at::vec::map<VT>([](auto x) { return x; }, y_b, x_b1, len);
        for (const auto i : c10::irange(len)) {
          ASSERT_TRUE(cmp(y_f[i], y_b[i])) << "Failure Details:\nTest Seed to reproduce: " << seed
              << "\nmap, Length: " << len << "; index: " << i << "; fp32 reference: " << y_f[i] << "; bf16 value: " << RT(y_b[i]);
        }
      }
      // Map - For float32 in, reduced floating points out
      for (int64_t len = 1; len <= N; len++) {
        at::vec::map<RT>([](auto x) { return x; }, y_f, x_f1, len);
        at::vec::map<VT>([](auto x) { return x; }, y_b, x_f1, len);
        for (const auto i : c10::irange(len)) {
          ASSERT_TRUE(cmp(y_f[i], y_b[i])) << "Failure Details:\nTest Seed to reproduce: " << seed
              << "\nmap, Length: " << len << "; index: " << i << "; fp32 reference: " << y_f[i] << "; bf16 value: " << RT(y_b[i]);
        }
      }
      // Map2
      for (int64_t len = 1; len <= N; len++) {
        at::vec::map2<RT>([](auto x, auto y) { return x + y; }, y_f, x_f1, x_f2, len);
        at::vec::map2<VT>([](auto x, auto y) { return x + y; }, y_b, x_b1, x_b2, len);
        for (const auto i : c10::irange(len)) {
          ASSERT_TRUE(cmp(y_f[i], y_b[i])) << "Failure Details:\nTest Seed to reproduce: " << seed
              << "\nmap2, Length: " << len << "; index: " << i << "; fp32 reference: " << y_f[i] << "; bf16 value: " << RT(y_b[i]);
        }
      }
      // Map3
      for (int64_t len = 1; len <= N; len++) {
        at::vec::map3<RT>([](auto x, auto y, auto z) { return x + y * z; }, y_f, x_f1, x_f2, x_f3, len);
        at::vec::map3<VT>([](auto x, auto y, auto z) { return x + y * z; }, y_b, x_b1, x_b2, x_b3, len);
        for (const auto i : c10::irange(len)) {
          ASSERT_TRUE(cmp(y_f[i], y_b[i])) << "Failure Details:\nTest Seed to reproduce: " << seed
              << "\nmap3, Length: " << len << "; index: " << i << "; fp32 reference: " << y_f[i] << "; bf16 value: " << RT(y_b[i]);
        }
      }
      // Map4
      for (int64_t len = 1; len <= N; len++) {
         at::vec::map4<RT>([](auto x, auto y, auto z, auto w) { return x + y * z - w; }, y_f, x_f1, x_f2, x_f3, x_f4, len);
         at::vec::map4<VT>([](auto x, auto y, auto z, auto w) { return x + y * z - w; }, y_b, x_b1, x_b2, x_b3, x_b4, len);
         for (const auto i : c10::irange(len)) {
           ASSERT_TRUE(cmp(y_f[i], y_b[i])) << "Failure Details:\nTest Seed to reproduce: " << seed
               << "\nmap4, Length: " << len << "; index: " << i << "; fp32 reference: " << y_f[i] << "; bf16 value: " << RT(y_b[i]);
         }
      }
    }
    // The pointer convert from double to Half/BFloat16 has vectorized
    // specializations; c10::convert rounds once.
    template <typename T>
    void test_convert_from_double() {
      constexpr double inf = std::numeric_limits<double>::infinity();
      const double flt_max = std::numeric_limits<float>::max();
      std::vector<double> xs = {
          0.0, -0.0, inf, -inf, std::numeric_limits<double>::quiet_NaN(),
          flt_max, -flt_max, std::nextafter(flt_max, inf), 1e39, -1e39,
          0x1p-140, -0x1.8p-140, 0x1p-149, 0x1.0000001p-130};
      // Every finite value, the midpoints to the next encoding (past the
      // largest value, to the next one were the exponent range wider), and
      // their neighbours.
      const auto value = [](int bits) {
        return static_cast<double>(
            static_cast<float>(T(static_cast<uint16_t>(bits), T::from_bits())));
      };
      for (const auto i : c10::irange(0xFFFF)) {
        const double v = value(i);
        if (!std::isfinite(v)) {
          continue;
        }
        double next = value(i + 1);
        if (!std::isfinite(next)) {
          next = 2 * v - value(i - 1);
        }
        const double mid = (v + next) / 2;
        xs.insert(
            xs.end(),
            {v, mid, std::nextafter(mid, -inf), std::nextafter(mid, inf)});
      }
      // Leave a tail after the vectorized loop.
      while (xs.size() % 64 != 37) {
        xs.push_back(1.0 + static_cast<double>(xs.size()) * 0x1p-40);
      }
      std::vector<T> actual(xs.size());
      at::vec::convert(xs.data(), actual.data(), static_cast<int64_t>(xs.size()));
      for (const auto i : c10::irange(xs.size())) {
        const T expected = c10::convert<T>(xs[i]);
        const bool same = std::isnan(static_cast<float>(expected))
            ? std::isnan(static_cast<float>(actual[i]))
            : actual[i].x == expected.x;
        ASSERT_TRUE(same) << "x=" << xs[i] << " at " << i << ": got "
                          << actual[i] << ", expected " << expected;
      }
    }
    TEST(ConvertFromDoubleTest, Half) {
      test_convert_from_double<c10::Half>();
    }
    TEST(ConvertFromDoubleTest, BFloat16) {
      test_convert_from_double<c10::BFloat16>();
    }
    TEST(HalfConversionTest, HalfFloat) {
      float f32s[100];
      for (const auto i : c10::irange(100)) {
        f32s[i] = static_cast<float>(i + 0.3);
      }
      for (const auto i : c10::irange(100)) {
      #if (defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)) && \
          !defined(__APPLE__)
        uint16_t u16 = at::vec::float2half_scalar(f32s[i]);
        float x = at::vec::half2float_scalar(u16);
      #else
        uint16_t u16 = c10::detail::fp16_ieee_from_fp32_value(f32s[i]);
        float x = c10::detail::fp16_ieee_to_fp32_value(u16);
      #endif

        EXPECT_EQ(u16, c10::detail::fp16_ieee_from_fp32_value(f32s[i]))
            << "Test failed for float to uint16 " << f32s[i] << '\n';
        EXPECT_EQ(x, c10::detail::fp16_ieee_to_fp32_value(u16))
            << "Test failed for uint16 to float " << u16 << '\n';
      }
    }
    TEST(FP8E4M3Test, FP8E4M3ConversionFloat) {
      for (uint32_t index = 0; index < 256; ++index) {
        uint8_t input = static_cast<uint8_t>(index);
      #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
        float f32 = at::vec::fp8e4m3_to_fp32_scalar(input);
        uint8_t u8 = at::vec::fp32_to_fp8e4m3_scalar(f32);
      #else
        float f32 = c10::detail::fp8e4m3fn_to_fp32_value(input);
        uint8_t u8 = c10::detail::fp8e4m3fn_from_fp32_value(f32);
      #endif
        if (index == 255 || index == 127) {
          // EXPECT_EQ failed to check nan
          EXPECT_TRUE(std::isnan(f32));
        } else {
          EXPECT_EQ(f32, c10::detail::fp8e4m3fn_to_fp32_value(input))
              << "Test failed for u8 to float " << input << '\n';
        }
        EXPECT_EQ(u8, c10::detail::fp8e4m3fn_from_fp32_value(f32))
            << "Test failed for float to u8 " << f32 << '\n';
      }
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryAdd) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 + f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 + f8_e4m3_1;
          }
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinarySub) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 - f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 - f8_e4m3_1;
          }
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryMul) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 * f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 * f8_e4m3_1;
          }
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryDiv) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 / f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 / f8_e4m3_1;
          }
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryEQ) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 == f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 == f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryNE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 != f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 != f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryGT) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 > f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 > f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryGE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 >= f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 >= f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryLT) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 < f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 < f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E4M3Test, FP8E4M3BinaryLE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e4m3(
          [](c10::Float8_e4m3fn f8_e4m3_0, c10::Float8_e4m3fn f8_e4m3_1) {
            return f8_e4m3_0 <= f8_e4m3_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_0,
            at::vec::Vectorized<c10::Float8_e4m3fn> f8_e4m3_1) {
            return f8_e4m3_0 <= f8_e4m3_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2ConversionFloat) {
      for (uint32_t index = 0; index < 256; ++index) {
        uint8_t input = static_cast<uint8_t>(index);
      #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
        float f32 = at::vec::fp8e5m2_to_fp32_scalar(input);
        uint8_t u8 = at::vec::fp32_to_fp8e5m2_scalar(f32);
      #else
        float f32 = c10::detail::fp8e5m2_to_fp32_value(input);
        uint8_t u8 = c10::detail::fp8e5m2_from_fp32_value(f32);
      #endif
        if (index == 255 || index == 127 || index == 254 || index == 126 || index == 253 || index == 125) {
          // EXPECT_EQ failed to check nan
          EXPECT_TRUE(std::isnan(f32));
        } else {
          EXPECT_EQ(f32, c10::detail::fp8e5m2_to_fp32_value(input))
              << "Test failed for u8 to float " << input << '\n';
        }
        EXPECT_EQ(u8, c10::detail::fp8e5m2_from_fp32_value(f32))
            << "Test failed for float to u8 " << f32 << '\n';
      }
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryAdd) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 + f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 + f8_e5m2_1;
          }
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinarySub) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 - f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 - f8_e5m2_1;
          }
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryMul) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 * f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 * f8_e5m2_1;
          }
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryDiv) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 / f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 / f8_e5m2_1;
          }
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryEQ) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 == f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 == f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryNE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 != f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 != f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryGT) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 > f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 > f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryGE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 >= f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 >= f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryLT) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 < f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 < f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TEST(FP8E5M2Test, FP8E5M2BinaryLE) {
    #if defined(CPU_CAPABILITY_AVX512) && !defined(__APPLE__) && !defined(_MSC_VER)
      test_binary_fp8_e5m2(
          [](c10::Float8_e5m2 f8_e5m2_0, c10::Float8_e5m2 f8_e5m2_1) {
            return f8_e5m2_0 <= f8_e5m2_1;
          },
          [](
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_0,
            at::vec::Vectorized<c10::Float8_e5m2> f8_e5m2_1) {
            return f8_e5m2_0 <= f8_e5m2_1;
          },
          true
      );
    #endif
    }
    TYPED_TEST(InfiniteTests, HasInfNan) {
      using vec = TypeParam;
      using VT = UholdType<TypeParam>;
      auto vec_size = vec::size();
      VT values[20];
      for (const auto i : c10::irange(20)) {
        values[i] = i + 0.3;
      }
      auto vec_val = vec::loadu(values);
      auto seed = TestSeed();
      ValueGen<int> generator(int(0), int(vec_size - 1), seed);
      int index = generator.get();
      int nanBits = 0x7FC00000;
      VT v_nan = static_cast<VT>(*(float *)&nanBits);
      values[index] = v_nan;
      auto vec_nan = vec::loadu(values);
      int infBits = 0x7F800000;
      VT v_pinf = static_cast<VT>(*(float *)&infBits);
      values[index] = v_pinf;
      auto vec_pinf = vec::loadu(values);
      unsigned int negInfBits = 0xFF800000;
      VT v_ninf  = static_cast<VT>(*(float *)&negInfBits);
      values[index] = v_ninf;
      auto vec_ninf = vec::loadu(values);

      ASSERT_TRUE(!(vec_val.has_inf_nan())) << "Test failed for normal value\n";
      ASSERT_TRUE(vec_nan.has_inf_nan()) << "Test failed for NAN\n";
      ASSERT_TRUE(vec_pinf.has_inf_nan()) << "Test failed for positive Infinity\n";
      ASSERT_TRUE(vec_ninf.has_inf_nan()) << "Test failed for negative Infinity\n";
    }
// Building below for SVE with gcc-13 fails with following internal error
// during GIMPLE pass: sink
// In member function ‘virtual void {anonymous}::VecConvertBFloat16_ExhaustiveToFloat_Test::TestBody()’:
// vec_test_all_types.cpp:2265:10: internal compiler error: Segmentation fault
// 2265 |     TEST(VecConvertBFloat16, ExhaustiveToFloat) {
#if !defined(CPU_CAPABILITY_SVE256) && !defined(CPU_CAPABILITY_SVE128)
    template <typename vec, typename dst_t>
    void test_convert_to(const char* dst_t_name) {
      using src_t = ValueType<vec>;
      constexpr auto N = vec::size();
      CACHE_ALIGN src_t x[N];
      CACHE_ALIGN dst_t y[N];
      CACHE_ALIGN dst_t ref[N];
      auto seed = TestSeed();
      auto low = std::is_signed_v<dst_t> ? src_t(-100) : src_t(0);
      ValueGen<src_t> generator(low, src_t(100), seed);
      for (const auto i : c10::irange(N)) {
        x[i] = generator.get();
      }
      for (const auto i : c10::irange(N)) {
        ref[i] = c10::convert<dst_t>(x[i]);
      }
      auto x_vec = vec::loadu(x);
      auto y_vec = at::vec::convert<dst_t>(x_vec);
      constexpr int num_dst_elements =
        std::min(N, at::vec::Vectorized<dst_t>::size());
      y_vec.store(y, num_dst_elements);
      for (const auto i : c10::irange(num_dst_elements)) {
        if (check_both_nan(y[i], ref[i])) {
          continue;
        }
        ASSERT_EQ(y[i], ref[i])
          << "Failure Details:nTest Seed to reproduce: " << seed
          << " x[" << i << "]=" << x[i] << " dst_t=" << dst_t_name;
      }
      constexpr int dst_n = N / num_dst_elements;
      auto y_vec_n = at::vec::convert<dst_t, dst_n, src_t, 1>(
          at::vec::VectorizedN<src_t, 1>(x_vec));
      y_vec_n.store(y, N);
      for (const auto i : c10::irange(N)) {
        if (check_both_nan(y[i], ref[i])) {
          continue;
        }
        ASSERT_EQ(y[i], ref[i])
          << "Failure Details:nTest Seed to reproduce: " << seed
          << " x[" << i << "]=" << x[i] << " dst_t=" << dst_t_name;
      }
    }
    template <typename vec, int dst_n>
    void test_convert_8bit_to_float() {
      using src_t = ValueType<vec>;
      using dst_vec = at::vec::VectorizedN<float, dst_n>;
      constexpr int max_value = std::numeric_limits<src_t>::max();
      CACHE_ALIGN src_t input[vec::size()];
      CACHE_ALIGN float actual[dst_vec::size()];
      for (int base = std::numeric_limits<src_t>::min(); base <= max_value; base += dst_vec::size()) {
        for (const auto i : c10::irange(vec::size())) {
          input[i] = static_cast<src_t>(std::min(base + i, max_value));
        }
        const auto source = at::vec::VectorizedN<src_t, 1>(vec::loadu(input));
        at::vec::convert<float, dst_n, src_t, 1>(source).store(actual);
        for (const auto i : c10::irange(dst_vec::size())) {
          ASSERT_EQ(actual[i], static_cast<float>(input[i])) << "base=" << base << " lane=" << i;
        }
      }
    }
    TYPED_TEST(VecConvertTests8Bit, ToFloat) {
      test_convert_8bit_to_float<TypeParam, 1>();
      test_convert_8bit_to_float<TypeParam, 2>();
    }
    TYPED_TEST(VecConvertTests, Convert) {
      using vec = TypeParam;
      #define TEST_CONVERT_TO(dst_t) test_convert_to<vec, dst_t>(#dst_t)
      TEST_CONVERT_TO(int8_t);
      TEST_CONVERT_TO(uint8_t);
      TEST_CONVERT_TO(int16_t);
      TEST_CONVERT_TO(uint16_t);
      TEST_CONVERT_TO(int32_t);
      TEST_CONVERT_TO(uint32_t);
      TEST_CONVERT_TO(int64_t);
      TEST_CONVERT_TO(uint64_t);
      TEST_CONVERT_TO(c10::BFloat16);
      TEST_CONVERT_TO(c10::Half);
      TEST_CONVERT_TO(float);
      TEST_CONVERT_TO(double);
    }
    TYPED_TEST(VecConvertTestsReducedFloat, ConvertReduced) {
      using vec = TypeParam;
      TEST_CONVERT_TO(int8_t);
      TEST_CONVERT_TO(uint8_t);
      TEST_CONVERT_TO(float);
      #undef TEST_CONVERT_TO
    }
    TEST(VecConvertBFloat16, ExhaustiveToFloat) {
      for (unsigned int ii = 0; ii < 0xFFFF; ++ii) {
        c10::BFloat16 val(ii, c10::BFloat16::from_bits());
        const auto expected = static_cast<float>(val);
        CACHE_ALIGN float actual_vals[vfloat::size()];
        at::vec::convert<float>(vBFloat16(val)).store(actual_vals);
        for (auto actual_val : actual_vals) {
          EXPECT_EQ(c10::bit_cast<uint32_t>(expected), c10::bit_cast<uint32_t>(actual_val))
            << "convert-to-float failure for bf16 bit pattern "
            << std::hex << ii << std::dec;
        }
      }
    }
#endif
    template <typename vec>
    void test_convert_to_int_of_same_size(const std::vector<ValueType<vec>>& inputs) {
      using VT = ValueType<vec>;
      using IntVT = at::vec::int_same_size_t<VT>;
      constexpr auto N = vec::size();
      CACHE_ALIGN VT x[N];
      CACHE_ALIGN IntVT y[N];
      for (size_t base = 0; base < inputs.size(); base += N) {
        for (const auto i : c10::irange(N)) {
          x[i] = inputs[std::min(base + static_cast<size_t>(i), inputs.size() - 1)];
        }
        at::vec::convert_to_int_of_same_size(vec::loadu(x)).store(y);
        for (const auto i : c10::irange(N)) {
          ASSERT_EQ(y[i], static_cast<IntVT>(x[i]))
            << "Failure Details:\nx[" << i << "]=" << x[i];
        }
      }
    }
    // Inputs stay inside the range where static_cast to the integer type is
    // defined; conversion beyond it is UB and diverges between ISAs.
    TEST(VecConvert, DoubleToInt64) {
      test_convert_to_int_of_same_size<vdouble>({
          0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5,
          0x1p51, -0x1p51, 0x1p51 + 1.0, 0x1p52, -0x1p52, 0x1p53,
          0x1p62, -0x1p62, 0x1.fffffffffffffp62,
          -0x1p63, // INT64_MIN
          123456789.75, -123456789.75,
      });
    }
    TEST(VecConvert, FloatToInt32) {
      test_convert_to_int_of_same_size<vfloat>({
          0.0f, -0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 3.5f, -3.5f,
          0x1p22f, -0x1p22f, 0x1p23f, 0x1p30f, -0x1p30f,
          0x1.fffffep30f,
          -0x1p31f, // INT32_MIN
          123456.75f, -123456.75f,
      });
    }
    TYPED_TEST(VecMaskTests, MaskedLoad) {
      using vec = TypeParam;
      using src_t = ValueType<TypeParam>;
      constexpr auto size = vec::size();

    #define TEST_MASK_LOAD(dst_t, mask_t, mask_n)                           \
      do {                                                                  \
        constexpr int dst_size = at::vec::Vectorized<dst_t>::size();        \
        constexpr int dst_n = mask_n * size / dst_size;                     \
        if constexpr(dst_n * dst_size >= mask_n * size) {                   \
            CACHE_ALIGN dst_t x[mask_n * size];                             \
            CACHE_ALIGN dst_t y[mask_n * size];                             \
            CACHE_ALIGN dst_t ref[mask_n * size];                           \
            auto seed = TestSeed();                                         \
            dst_t generator_min = std::numeric_limits<dst_t>::is_signed ? dst_t(-100) : dst_t(0); \
            ValueGen<dst_t> generator(generator_min, dst_t(100), seed);     \
            for (const auto i : c10::irange(mask_n * size)) {               \
              x[i] = generator.get();                                       \
            }                                                               \
            auto vec_mask = generate_vec_mask<mask_t, mask_n>(seed);        \
            constexpr int rnd_n = (mask_n * size + dst_size - 1) / dst_size;\
            auto x_vec = vec_mask.template loadu<dst_t, rnd_n>(x);          \
            x_vec.store(y);                                                 \
            for (const auto i : c10::irange(mask_n * size)) {               \
                if (vec_mask.is_masked(i)) {                                \
                    ref[i] = x[i];                                          \
                } else {                                                    \
                    ref[i] = 0;                                             \
                }                                                           \
            }                                                               \
            for (const auto i : c10::irange(mask_n * size)) {               \
            ASSERT_EQ(y[i], ref[i])                                         \
                << "Failure Details:\nTest Seed to reproduce: " << seed;    \
            }                                                               \
        }                                                                   \
      } while (0)


    #define TEST_MASK_LOAD_N(N)                                      \
      TEST_MASK_LOAD(int8_t, src_t, N);                              \
      TEST_MASK_LOAD(uint8_t, src_t, N);                             \
      TEST_MASK_LOAD(int16_t, src_t, N);                             \
      TEST_MASK_LOAD(uint16_t, src_t, N);                            \
      TEST_MASK_LOAD(int32_t, src_t, N);                             \
      TEST_MASK_LOAD(uint32_t, src_t, N);                            \
      TEST_MASK_LOAD(int64_t, src_t, N);                             \
      TEST_MASK_LOAD(uint64_t, src_t, N);                            \
      TEST_MASK_LOAD(c10::BFloat16, src_t, N);                       \
      TEST_MASK_LOAD(c10::Half, src_t, N);                           \
      TEST_MASK_LOAD(float, src_t, N);                               \
      TEST_MASK_LOAD(double, src_t, N);

      TEST_MASK_LOAD_N(1)
      TEST_MASK_LOAD_N(2)
      TEST_MASK_LOAD_N(4)

    #undef TEST_MASK_LOAD
    #undef TEST_MASK_LOAD_N
    }
#if !defined(CPU_CAPABILITY_SVE256)
    TYPED_TEST(VecMaskTests, MaskedCheck) {
      using VT = ValueType<TypeParam>;
      using vec = TypeParam;
      constexpr auto size = vec::size();
    #define TEST_MASK_CHECK_N(N)                                                           \
      do {                                                                                 \
        auto vec_mask = create_vec_mask<VT, N>(0);                                         \
        ASSERT_TRUE(vec_mask.all_zero()) << "all_zero check failed";                       \
        vec_mask = create_vec_mask<VT, N>(-1);                                             \
        ASSERT_TRUE(vec_mask.all_masked()) << "all_masked check failed";                   \
        vec_mask = create_vec_mask<VT, N>(2);                                              \
        for (int i = 0; i < N; i ++) {                                                     \
          ASSERT_TRUE(vec_mask.is_masked(1 + i * size)) << "is_masked(1) check failed";    \
          ASSERT_TRUE(!vec_mask.is_masked(0 + i * size)) << "!is_masked(0) check failed";  \
        }                                                                                  \
      } while (0)

      TEST_MASK_CHECK_N(1);
      TEST_MASK_CHECK_N(2);
      TEST_MASK_CHECK_N(4);

    #undef TEST_MASK_CHECK_N
    }
#endif
#if !defined(CPU_CAPABILITY_SVE256)
    TYPED_TEST(VecMaskTests, ToFrom) {
      using vec = TypeParam;
      using VT = ValueType<TypeParam>;
      constexpr auto N = vec::size();
      auto vec_mask = at::vec::VecMask<VT, 1>::from(1);
      ASSERT_TRUE(vec_mask.all_masked()) << "expect all_masked with from(1)";
      vec_mask = at::vec::VecMask<VT, 1>::from(0);
      ASSERT_TRUE(vec_mask.all_zero()) << "expect all_zero with from(0)";

      CACHE_ALIGN VT x[N];
      CACHE_ALIGN VT y[N];
      auto seed = TestSeed();
      ValueGen<VT> generator(VT(0), VT(2), seed);
      for (const auto i : c10::irange(N)) {
        x[i] = generator.get();
      }
      auto x_vec = vec::loadu(x);
      vec_mask = at::vec::VecMask<VT, 1>::template from<VT, 1>(x_vec);
      auto y_vec = vec_mask.template to<VT, 1>();
      y_vec.store(y);
      for (const auto i : c10::irange(N)) {
        ASSERT_EQ(y[i] != 0, x[i] != 0)
            << "Failure Details:\nTest Seed to reproduce: " << seed;
      }
    }
#endif
#if !defined(CPU_CAPABILITY_SVE256)
    TYPED_TEST(VecMaskTests, Cast) {
      using vec = TypeParam;
      using src_t = ValueType<TypeParam>;
      constexpr auto size = vec::size();

    #define TEST_MASK_CAST(dst_t, mask_t, mask_n)                      \
      do {                                                             \
        constexpr int num_dst_elements =                               \
            std::min(size, at::vec::Vectorized<dst_t>::size());        \
        constexpr int dst_n = mask_n * size / num_dst_elements;        \
        CACHE_ALIGN mask_t x[mask_n * size];                           \
        CACHE_ALIGN dst_t y[at::vec::VectorizedN<dst_t, dst_n>::size()]; \
        auto seed = TestSeed();                                        \
        auto vec_mask = generate_vec_mask<mask_t, mask_n>(seed);       \
        auto vec_mask_new = vec_mask.template cast<dst_t, dst_n>();    \
        vec_mask.template to<mask_t, mask_n>().store(x);               \
        vec_mask_new.template to<dst_t, dst_n>().store(y);             \
        for (const auto i : c10::irange(mask_n * size)) {              \
          ASSERT_EQ(y[i], x[i])                                        \
              << "Failure Details:\nTest Seed to reproduce: " << seed; \
        }                                                              \
      } while (0)

    #define TEST_MASK_CAST_N(N)                                      \
      TEST_MASK_CAST(int8_t, src_t, N);                              \
      TEST_MASK_CAST(uint8_t, src_t, N);                             \
      TEST_MASK_CAST(int16_t, src_t, N);                             \
      TEST_MASK_CAST(uint16_t, src_t, N);                            \
      TEST_MASK_CAST(int32_t, src_t, N);                             \
      TEST_MASK_CAST(uint32_t, src_t, N);                            \
      TEST_MASK_CAST(int64_t, src_t, N);                             \
      TEST_MASK_CAST(uint64_t, src_t, N);                            \
      TEST_MASK_CAST(c10::BFloat16, src_t, N);                       \
      TEST_MASK_CAST(c10::Half, src_t, N);                           \
      TEST_MASK_CAST(float, src_t, N);                               \
      TEST_MASK_CAST(double, src_t, N);

      TEST_MASK_CAST_N(1)
      TEST_MASK_CAST_N(2)
      TEST_MASK_CAST_N(4)

    #undef TEST_MASK_CAST
    #undef TEST_MASK_CAST_N
    }
#endif
#else
#error GTEST does not have TYPED_TEST
#endif
}  // namespace
