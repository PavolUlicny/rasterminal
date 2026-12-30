#include "src/output/kitty/checksums.h"
#include "src/output/kitty/png_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/kitty/png_filter_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

#undef PNG_VECTORS
#define PNG_VECTORS (HWY_MAX_BYTES >= 16)

namespace kitty::HWY_NAMESPACE
{
    namespace
    {
        // What the filters predict a byte from.
        struct Around
        {
            int left;
            int above;
            int corner;
        };

        HWY_INLINE Around around(const uint8_t *row, const uint8_t *above, size_t i, size_t pixel_bytes)
        {
            const bool first = i < pixel_bytes;
            return { first ? 0 : row[i - pixel_bytes], above[i], first ? 0 : above[i - pixel_bytes] };
        }

        HWY_INLINE int paeth(Around a)
        {
            const int to_left = std::abs(a.above - a.corner);
            const int to_above = std::abs(a.left - a.corner);
            const int to_corner = std::abs(a.left + a.above - (2 * a.corner));
            return to_corner < std::min(to_left, to_above) ? a.corner : to_left <= to_above ? a.left : a.above;
        }

        template <PngFilter Filter> HWY_INLINE uint8_t residual(uint8_t value, Around a)
        {
            const int predicted = Filter == PngFilter::Sub       ? a.left
                                  : Filter == PngFilter::Up      ? a.above
                                  : Filter == PngFilter::Average ? (a.left + a.above) / 2
                                                                 : paeth(a);
            return static_cast<uint8_t>(value - predicted);
        }

        HWY_INLINE uint64_t cost(uint8_t residual)
        {
            return residual < 128 ? residual : 256u - residual;
        }

        void add_costs(
            FilterCosts &costs, const uint8_t *row, const uint8_t *above, size_t begin, size_t end, size_t pixel_bytes
        )
        {
            for (size_t i = begin; i < end; i++)
            {
                const Around a = around(row, above, i, pixel_bytes);
                costs[static_cast<size_t>(PngFilter::Sub)] += cost(residual<PngFilter::Sub>(row[i], a));
                costs[static_cast<size_t>(PngFilter::Up)] += cost(residual<PngFilter::Up>(row[i], a));
                costs[static_cast<size_t>(PngFilter::Average)] += cost(residual<PngFilter::Average>(row[i], a));
                costs[static_cast<size_t>(PngFilter::Paeth)] += cost(residual<PngFilter::Paeth>(row[i], a));
            }
        }

#if PNG_VECTORS
        namespace hn = hwy::HWY_NAMESPACE;
        using D = hn::FixedTag<uint8_t, 16>;
        using V = hn::Vec<D>;
        constexpr size_t LANES = 16;

        struct AroundVectors
        {
            V left;
            V above;
            V corner;
        };

        HWY_INLINE AroundVectors load_around(const uint8_t *row, const uint8_t *above, size_t i, size_t pixel_bytes)
        {
            const D d;
            return { hn::LoadU(d, row + i - pixel_bytes), hn::LoadU(d, above + i),
                     hn::LoadU(d, above + i - pixel_bytes) };
        }

        template <PngFilter Filter> HWY_INLINE V residual(V value, AroundVectors a)
        {
            const D d;
            if constexpr (Filter == PngFilter::Sub)
            {
                return hn::Sub(value, a.left);
            }
            else if constexpr (Filter == PngFilter::Up)
            {
                return hn::Sub(value, a.above);
            }
            else if constexpr (Filter == PngFilter::Average)
            {
                // The vector average rounds up and PNG's down.
                const V odd = hn::And(hn::Xor(a.left, a.above), hn::Set(d, 1));
                return hn::Sub(value, hn::Sub(hn::AverageRound(a.left, a.above), odd));
            }
            else
            {
                const V above_over = hn::SaturatedSub(a.above, a.corner);
                const V above_under = hn::SaturatedSub(a.corner, a.above);
                const V left_over = hn::SaturatedSub(a.left, a.corner);
                const V left_under = hn::SaturatedSub(a.corner, a.left);
                const V to_left = hn::Or(above_over, above_under);
                const V to_above = hn::Or(left_over, left_under);
                const V least = hn::Min(to_left, to_above);
                // With the corner between the two, this is its distance. Else it is the larger of the
                // two distances, and the corner's is larger still: either way it does not win.
                const V to_corner = hn::Max(hn::AbsDiff(above_over, left_under), hn::AbsDiff(above_under, left_over));
                const V side = hn::IfThenElse(hn::Eq(to_left, least), a.left, a.above);
                return hn::Sub(value, hn::IfThenElse(hn::Ge(to_corner, least), side, a.corner));
            }
        }

        template <PngFilter Filter> HWY_INLINE hn::Vec<hn::Repartition<uint64_t, D>> costs_of(V value, AroundVectors a)
        {
            // Of residuals as signed bytes. That of -128 is 128 again as an unsigned one.
            const hn::Repartition<int8_t, D> d8;
            return hn::SumsOf8(hn::BitCast(D(), hn::Abs(hn::BitCast(d8, residual<Filter>(value, a)))));
        }
#endif

        void pack_rgb(const uint8_t *rgba, size_t pixels, uint8_t *rgb) noexcept
        {
// Without byte shuffles the plain loop is faster.
#if PNG_VECTORS && HWY_TARGET != HWY_SSE2
            const D d;
            for (; pixels >= LANES; pixels -= LANES)
            {
                V red;
                V green;
                V blue;
                V alpha;
                hn::LoadInterleaved4(d, rgba, red, green, blue, alpha);
                hn::StoreInterleaved3(red, green, blue, d, rgb);
                rgba += 4 * LANES;
                rgb += 3 * LANES;
            }
#endif
            for (; pixels > 0; pixels--)
            {
                rgb[0] = rgba[0];
                rgb[1] = rgba[1];
                rgb[2] = rgba[2];
                rgba += 4;
                rgb += 3;
            }
        }

        FilterCosts filter_costs(const uint8_t *row, const uint8_t *above, size_t size, size_t pixel_bytes) noexcept
        {
            FilterCosts costs{};
            size_t i = std::min(size, pixel_bytes);
            add_costs(costs, row, above, 0, i, pixel_bytes);
#if PNG_VECTORS
            const D d;
            const hn::Repartition<uint64_t, D> d64;
            auto sub = hn::Zero(d64);
            auto up = hn::Zero(d64);
            auto average = hn::Zero(d64);
            auto paeth = hn::Zero(d64);
            for (; i + LANES <= size; i += LANES)
            {
                const V value = hn::LoadU(d, row + i);
                const AroundVectors a = load_around(row, above, i, pixel_bytes);
                sub = hn::Add(sub, costs_of<PngFilter::Sub>(value, a));
                up = hn::Add(up, costs_of<PngFilter::Up>(value, a));
                average = hn::Add(average, costs_of<PngFilter::Average>(value, a));
                paeth = hn::Add(paeth, costs_of<PngFilter::Paeth>(value, a));
            }
            costs[static_cast<size_t>(PngFilter::Sub)] += hn::ReduceSum(d64, sub);
            costs[static_cast<size_t>(PngFilter::Up)] += hn::ReduceSum(d64, up);
            costs[static_cast<size_t>(PngFilter::Average)] += hn::ReduceSum(d64, average);
            costs[static_cast<size_t>(PngFilter::Paeth)] += hn::ReduceSum(d64, paeth);
#endif
            add_costs(costs, row, above, i, size, pixel_bytes);
            return costs;
        }

        template <PngFilter Filter>
        HWY_NOINLINE void
        filter_with(const uint8_t *row, const uint8_t *above, size_t size, size_t pixel_bytes, uint8_t *residuals)
        {
            size_t i = 0;
            for (; i < std::min(size, pixel_bytes); i++)
            {
                residuals[i] = residual<Filter>(row[i], around(row, above, i, pixel_bytes));
            }
#if PNG_VECTORS
            const D d;
            for (; i + LANES <= size; i += LANES)
            {
                const AroundVectors a = load_around(row, above, i, pixel_bytes);
                hn::StoreU(residual<Filter>(hn::LoadU(d, row + i), a), d, residuals + i);
            }
#endif
            for (; i < size; i++)
            {
                residuals[i] = residual<Filter>(row[i], around(row, above, i, pixel_bytes));
            }
        }

        void filter(
            PngFilter filter,
            const uint8_t *row,
            const uint8_t *above,
            size_t size,
            size_t pixel_bytes,
            uint8_t *residuals
        ) noexcept
        {
            switch (filter)
            {
            case PngFilter::None:
                std::copy_n(row, size, residuals);
                break;
            case PngFilter::Sub:
                filter_with<PngFilter::Sub>(row, above, size, pixel_bytes, residuals);
                break;
            case PngFilter::Up:
                filter_with<PngFilter::Up>(row, above, size, pixel_bytes, residuals);
                break;
            case PngFilter::Average:
                filter_with<PngFilter::Average>(row, above, size, pixel_bytes, residuals);
                break;
            case PngFilter::Paeth:
                filter_with<PngFilter::Paeth>(row, above, size, pixel_bytes, residuals);
                break;
            }
        }

        void find_zeros(const uint8_t *bytes, size_t size, uint64_t *zeros) noexcept
        {
#if PNG_VECTORS
            const D d;
            for (; size >= 64; size -= 64, bytes += 64)
            {
                uint64_t word = 0;
                for (size_t part = 0; part < 4; part++)
                {
                    const auto zero = hn::Eq(hn::LoadU(d, bytes + (part * LANES)), hn::Zero(d));
                    word |= hn::BitsFromMask(d, zero) << (part * LANES);
                }
                *zeros++ = word;
            }
#endif
            for (; size > 0; zeros++)
            {
                const size_t count = std::min<size_t>(size, 64);
                uint64_t word = 0;
                for (size_t i = 0; i < count; i++)
                {
                    word |= uint64_t{ bytes[i] == 0 } << i;
                }
                *zeros = word;
                bytes += count;
                size -= count;
            }
        }

        uint32_t adler32(const uint8_t *bytes, size_t size) noexcept
        {
            // As many bytes as leave the second sum below 2^32 before its remainder is taken.
            constexpr size_t MOST = 5552;
            uint32_t sum = ADLER_START;
            uint32_t sums = 0;
            while (size > 0)
            {
                size_t count = std::min(size, MOST);
                size -= count;
#if PNG_VECTORS
                const D d;
                const hn::Repartition<int8_t, D> d8;
                const hn::Repartition<int16_t, D> d16;
                const hn::Repartition<int32_t, D> d32;
                const hn::Repartition<uint64_t, D> d64;
                const size_t vectors = count / LANES;
                count %= LANES;
                sums += static_cast<uint32_t>(vectors * LANES) * sum;
                auto totals = hn::Zero(d64);   // of the bytes so far
                auto previous = hn::Zero(d64); // of `totals` before each vector
                auto weighted = hn::Zero(d32);
                const auto weights = hn::Sub(hn::Set(d8, 16), hn::Iota(d8, 0));
                for (size_t i = 0; i < vectors; i++, bytes += LANES)
                {
                    const V value = hn::LoadU(d, bytes);
                    previous = hn::Add(previous, totals);
                    totals = hn::Add(totals, hn::SumsOf8(value));
                    const auto pairs = hn::SatWidenMulPairwiseAdd(d16, value, weights);
                    weighted = hn::Add(weighted, hn::WidenMulPairwiseAdd(d32, pairs, hn::Set(d16, 1)));
                }
                sum += static_cast<uint32_t>(hn::ReduceSum(d64, totals));
                sums += static_cast<uint32_t>(hn::ReduceSum(d64, previous) * LANES);
                sums += static_cast<uint32_t>(hn::ReduceSum(d32, weighted));
#endif
                for (; count > 0; count--)
                {
                    sum += *bytes++;
                    sums += sum;
                }
                sum %= ADLER_BASE;
                sums %= ADLER_BASE;
            }
            return sum | (sums << 16u);
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    PngFilterKernels level_filters()
    {
        return { &pack_rgb, &filter_costs, &filter, &find_zeros, &adler32 };
    }
} // namespace kitty::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace kitty
{
    HWY_EXPORT(level_filters);

    PngFilterKernels dispatched_png_filters()
    {
        return HWY_DYNAMIC_DISPATCH(level_filters)();
    }
} // namespace kitty
#endif
