#include "src/output/kitty/png_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/kitty/png_rounding_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

#undef PNG_VECTORS
#define PNG_VECTORS (HWY_MAX_BYTES >= 16)

namespace kitty::HWY_NAMESPACE
{
    namespace
    {
        // The value nearest to `value` whose residual is a multiple of BUSY_DIFFERENCE.
        HWY_INLINE int rounded(int value, int predicted)
        {
            const int residual = value - predicted;
            const int multiple = (std::abs(residual) + ROUNDING) / BUSY_DIFFERENCE * BUSY_DIFFERENCE;
            return std::clamp(predicted + (residual < 0 ? -multiple : multiple), 0, 255);
        }

#if PNG_VECTORS
        namespace hn = hwy::HWY_NAMESPACE;
        using D8 = hn::FixedTag<uint8_t, 16>;
        using V8 = hn::Vec<D8>;
        using D16 = hn::FixedTag<int16_t, 8>;
        constexpr size_t LANES = 16;

        // The same for 16-bit lanes, but not yet between 0 and 255.
        template <class D, class V> HWY_INLINE V rounded(D d, V value, V predicted)
        {
            // A multiplication that rounds to the nearest: residual / BUSY_DIFFERENCE is never halfway.
            const V third = hn::Set(d, (32768 + BUSY_DIFFERENCE - 1) / BUSY_DIFFERENCE);
            const V quotient = hn::MulFixedPoint15(hn::Sub(value, predicted), third);
            static_assert(BUSY_DIFFERENCE == 3);
            return hn::Add(predicted, hn::Add(quotient, hn::Add(quotient, quotient)));
        }
#endif

        HWY_INLINE bool is_busy(const uint8_t *pixel, const uint8_t *neighbor)
        {
            bool busy = false;
            for (size_t c = 0; c < 3; c++)
            {
                busy = busy || std::abs(pixel[c] - neighbor[c]) >= BUSY_DIFFERENCE;
            }
            return busy;
        }

        size_t
        find_busy(const uint8_t *row, const uint8_t *above, const uint8_t *below, size_t width, uint8_t *busy) noexcept
        {
            size_t count = 0;
            const auto check = [&](size_t x)
            {
                const uint8_t *pixel = row + (4 * x);
                const bool found = (x > 0 && is_busy(pixel, pixel - 4)) ||
                                   (x + 1 < width && is_busy(pixel, pixel + 4)) || is_busy(pixel, above + (4 * x)) ||
                                   is_busy(pixel, below + (4 * x));
                busy[x] = found ? 1 : 0;
                count += busy[x];
            };
            size_t x = 0;
            if (width > 0)
            {
                check(x++);
            }
#if PNG_VECTORS
            const D8 d;
            const hn::Repartition<int32_t, D8> d32;
            const hn::Repartition<uint64_t, D8> d64;
            const V8 colors =
                hn::Dup128VecFromValues(d, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0);
            // -1 in the pixels without a busy channel.
            const auto calm = [&](size_t at)
            {
                const uint8_t *from = row + (4 * at);
                const V8 pixel = hn::LoadU(d, from);
                const V8 left = hn::LoadU(d, from - 4);
                const V8 right = hn::LoadU(d, from + 4);
                const V8 up = hn::LoadU(d, above + (4 * at));
                const V8 down = hn::LoadU(d, below + (4 * at));
                const V8 most = hn::Max(hn::Max(left, right), hn::Max(up, down));
                const V8 least = hn::Min(hn::Min(left, right), hn::Min(up, down));
                const V8 farthest = hn::Max(hn::SaturatedSub(most, pixel), hn::SaturatedSub(pixel, least));
                const V8 beyond = hn::And(hn::SaturatedSub(farthest, hn::Set(d, BUSY_DIFFERENCE - 1)), colors);
                const auto dwords = hn::BitCast(d32, beyond);
                return hn::VecFromMask(d32, hn::Eq(dwords, hn::Zero(d32)));
            };
            auto counts = hn::Zero(d64);
            for (; x + LANES + 1 <= width; x += LANES)
            {
                const D16 d16;
                const hn::Repartition<int8_t, D8> d8;
                const auto low = hn::OrderedDemote2To(d16, calm(x), calm(x + 4));
                const auto high = hn::OrderedDemote2To(d16, calm(x + 8), calm(x + 12));
                const V8 found = hn::BitCast(d, hn::Add(hn::OrderedDemote2To(d8, low, high), hn::Set(d8, 1)));
                hn::StoreU(found, d, busy + x);
                counts = hn::Add(counts, hn::SumsOf8(found));
            }
            count += static_cast<uint32_t>(hn::ReduceSum(d64, counts));
#endif
            while (x < width)
            {
                check(x++);
            }
            return count;
        }

        // Predicts `pixels` pixels from the ones above.
        template <size_t PixelBytes> HWY_INLINE void round_up_plain(RoundedRow row, size_t pixels)
        {
            for (; pixels > 0; pixels--)
            {
                for (size_t c = 0; c < PixelBytes; c++)
                {
                    const bool round = *row.busy != 0 && c < 3;
                    const int shown = round ? rounded(row.rgba[c], row.above[c]) : row.rgba[c];
                    row.residuals[c] = static_cast<uint8_t>(shown - row.above[c]);
                    row.shown[c] = static_cast<uint8_t>(shown);
                }
                row.rgba += 4;
                row.busy++;
                row.above += PixelBytes;
                row.shown += PixelBytes;
                row.residuals += PixelBytes;
            }
        }

        void round_up(const RoundedRow &rounded_row, size_t width, size_t pixel_bytes) noexcept
        {
            // NOLINTNEXTLINE(misc-const-correctness): the loop that moves it is not in every level
            RoundedRow row = rounded_row;
// Without byte shuffles, taking pixels apart costs more than the vectors save.
#if PNG_VECTORS && HWY_TARGET != HWY_SSE2
            const D8 d;
            const D16 d16;
            for (; width >= LANES; width -= LANES)
            {
                V8 value[4];
                V8 above[4];
                hn::LoadInterleaved4(d, row.rgba, value[0], value[1], value[2], value[3]);
                if (pixel_bytes == 3)
                {
                    hn::LoadInterleaved3(d, row.above, above[0], above[1], above[2]);
                }
                else
                {
                    hn::LoadInterleaved4(d, row.above, above[0], above[1], above[2], above[3]);
                }
                const auto exact = hn::Eq(hn::LoadU(d, row.busy), hn::Zero(d));
                V8 shown[4];
                V8 residuals[4];
                for (size_t c = 0; c < 3; c++)
                {
                    const auto low = rounded(d16, hn::PromoteLowerTo(d16, value[c]), hn::PromoteLowerTo(d16, above[c]));
                    const auto high =
                        rounded(d16, hn::PromoteUpperTo(d16, value[c]), hn::PromoteUpperTo(d16, above[c]));
                    shown[c] = hn::IfThenElse(exact, value[c], hn::OrderedDemote2To(d, low, high));
                    residuals[c] = hn::Sub(shown[c], above[c]);
                }
                if (pixel_bytes == 3)
                {
                    hn::StoreInterleaved3(shown[0], shown[1], shown[2], d, row.shown);
                    hn::StoreInterleaved3(residuals[0], residuals[1], residuals[2], d, row.residuals);
                }
                else
                {
                    residuals[3] = hn::Sub(value[3], above[3]);
                    hn::StoreInterleaved4(shown[0], shown[1], shown[2], value[3], d, row.shown);
                    hn::StoreInterleaved4(residuals[0], residuals[1], residuals[2], residuals[3], d, row.residuals);
                }
                row.rgba += 4 * LANES;
                row.busy += LANES;
                row.above += pixel_bytes * LANES;
                row.shown += pixel_bytes * LANES;
                row.residuals += pixel_bytes * LANES;
            }
#endif
            if (pixel_bytes == 3)
            {
                round_up_plain<3>(row, width);
            }
            else
            {
                round_up_plain<4>(row, width);
            }
        }

#if PNG_VECTORS
        // Two rows side by side, pixel by pixel, since each prediction needs the pixel to the left as
        // rounded. The rows can be at different places.
        template <size_t PixelBytes> class PaethPair
        {
          public:
            HWY_INLINE PaethPair() : m_left(hn::Zero(D16())), m_corner(hn::Zero(D16())) {}

            HWY_INLINE void round(const RoundedRow &low, size_t low_x, const RoundedRow &high, size_t high_x)
            {
                const D16 d;
                // Pixels take four lanes, of which RGB uses three.
                constexpr int16_t ALPHA = PixelBytes == 4 ? 255 : 0;
                alignas(16) static constexpr int16_t USED[8] = { 255, 255, 255, ALPHA, 255, 255, 255, ALPHA };
                const V used = hn::Load(d, USED);
                const V value = hn::And(load(low.rgba + (4 * low_x), high.rgba + (4 * high_x)), used);
                const V above = load(low.above + (PixelBytes * low_x), high.above + (PixelBytes * high_x));

                const V from_left = hn::Sub(above, m_corner);
                const V from_above = hn::Sub(m_left, m_corner);
                const V to_left = hn::Abs(from_left);
                const V to_above = hn::Abs(from_above);
                const V to_corner = hn::Abs(hn::Add(from_left, from_above));
                const V side = hn::IfThenElse(hn::Gt(to_left, to_above), above, m_left);
                const V predicted = hn::IfThenElse(hn::Lt(to_corner, hn::Min(to_left, to_above)), m_corner, side);

                const V nearest = hn::Min(hn::Max(rounded(d, value, predicted), hn::Zero(d)), hn::Set(d, 255));
                const V shown = hn::IfThenElse(busy(low.busy[low_x], high.busy[high_x]), nearest, value);
                const V residuals = hn::And(hn::Sub(shown, predicted), used);
                store(shown, low.shown + (PixelBytes * low_x), high.shown + (PixelBytes * high_x));
                store(residuals, low.residuals + (PixelBytes * low_x), high.residuals + (PixelBytes * high_x));
                m_left = shown;
                m_corner = above;
            }

          private:
            using V = hn::Vec<D16>;
            using D32 = hn::FixedTag<uint32_t, 4>;

            static HWY_INLINE V load(const uint8_t *low, const uint8_t *high)
            {
                const hn::FixedTag<uint8_t, 4> pixel;
                const hn::FixedTag<uint8_t, 8> both;
                return hn::PromoteTo(D16(), hn::Combine(both, hn::LoadU(pixel, high), hn::LoadU(pixel, low)));
            }

            static HWY_INLINE void store(V values, uint8_t *low, uint8_t *high)
            {
                const hn::FixedTag<uint8_t, 4> pixel;
                const hn::FixedTag<uint8_t, 8> both;
                const auto bytes = hn::DemoteTo(both, values);
                hn::StoreU(hn::LowerHalf(pixel, bytes), pixel, low);
                hn::StoreU(hn::UpperHalf(pixel, bytes), pixel, high);
            }

            // The colors of the busy ones of two pixels.
            static HWY_INLINE hn::Mask<D16> busy(uint8_t low, uint8_t high)
            {
                alignas(8) static constexpr int16_t LANES_OF[2][4] = { { 0, 0, 0, 0 }, { -1, -1, -1, 0 } };
                const hn::FixedTag<int16_t, 4> pixel;
                return hn::MaskFromVec(
                    hn::Combine(D16(), hn::Load(pixel, LANES_OF[high]), hn::Load(pixel, LANES_OF[low]))
                );
            }

            V m_left;
            V m_corner;
        };

        template <size_t PixelBytes> void round_paeth_rows(const RoundedRow *rows, size_t count, size_t width)
        {
            // A row reads what the one above has written. This far behind, those bytes have left the
            // store buffer, so a load that spans two stores does not stall.
            constexpr size_t LAG = 16;
            // What rows without a pixel to round work on. Its zeros keep the state of a row that has
            // not begun at zero.
            static constexpr uint8_t NOTHING[4] = {};
            uint8_t unused[4];
            const RoundedRow idle = { NOTHING, NOTHING, NOTHING, unused, unused };

            PaethPair<PixelBytes> low;
            PaethPair<PixelBytes> high;
            const size_t end = width + ((count - 1) * LAG);
            for (size_t step = 0; step < end;)
            {
                // No row begins or ends between `step` and `until`.
                size_t until = end;
                RoundedRow work[PAETH_ROWS];
                size_t behind[PAETH_ROWS];
                size_t moving[PAETH_ROWS]; // all bits, or none to stay in place
                for (size_t i = 0; i < PAETH_ROWS; i++)
                {
                    const size_t first = i * LAG;
                    const bool active = i < count && step >= first && step < first + width;
                    work[i] = active ? rows[i] : idle;
                    behind[i] = first;
                    moving[i] = active ? ~size_t{ 0 } : 0;
                    for (const size_t edge : { first, first + width })
                    {
                        until = edge > step ? std::min(until, edge) : until;
                    }
                }
                const auto place = [&](size_t i) { return (step - behind[i]) & moving[i]; };
                if (count <= 2)
                {
                    for (; step < until; step++)
                    {
                        low.round(work[0], place(0), work[1], place(1));
                    }
                    continue;
                }
                for (; step < until; step++)
                {
                    low.round(work[0], place(0), work[1], place(1));
                    high.round(work[2], place(2), work[3], place(3));
                }
            }
        }
#else
        template <size_t PixelBytes> void round_paeth_rows(const RoundedRow *rows, size_t count, size_t width)
        {
            for (size_t i = 0; i < count; i++)
            {
                const RoundedRow &row = rows[i];
                for (size_t at = 0; at < width * PixelBytes; at++)
                {
                    const size_t x = at / PixelBytes;
                    const size_t c = at % PixelBytes;
                    const int left = x > 0 ? row.shown[at - PixelBytes] : 0;
                    const int above = row.above[at];
                    const int corner = x > 0 ? row.above[at - PixelBytes] : 0;
                    const int to_left = std::abs(above - corner);
                    const int to_above = std::abs(left - corner);
                    const int to_corner = std::abs(left + above - (2 * corner));
                    const int side = to_left > to_above ? above : left;
                    const int predicted = to_corner < std::min(to_left, to_above) ? corner : side;
                    const int value = row.rgba[(4 * x) + c];
                    const int shown = row.busy[x] != 0 && c < 3 ? rounded(value, predicted) : value;
                    row.shown[at] = static_cast<uint8_t>(shown);
                    row.residuals[at] = static_cast<uint8_t>(shown - predicted);
                }
            }
        }
#endif

        void round_paeth(const RoundedRow *rows, size_t count, size_t width, size_t pixel_bytes) noexcept
        {
            if (pixel_bytes == 3)
            {
                round_paeth_rows<3>(rows, count, width);
            }
            else
            {
                round_paeth_rows<4>(rows, count, width);
            }
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    PngRoundingKernels level_rounding()
    {
        return { &find_busy, &round_up, &round_paeth };
    }
} // namespace kitty::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace kitty
{
    HWY_EXPORT(level_rounding);

    PngRoundingKernels dispatched_png_rounding()
    {
        return HWY_DYNAMIC_DISPATCH(level_rounding)();
    }
} // namespace kitty
#endif
