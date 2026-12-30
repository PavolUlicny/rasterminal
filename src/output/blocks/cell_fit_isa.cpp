#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/blocks/cell_fit_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

namespace blocks::HWY_NAMESPACE
{
    namespace
    {
#if HWY_MAX_BYTES >= 16
        namespace hn = hwy::HWY_NAMESPACE;
        using D8 = hn::FixedTag<uint8_t, 16>;
        using D16 = hn::FixedTag<int16_t, 8>;
        using D32 = hn::FixedTag<int32_t, 4>;
        using DF = hn::FixedTag<float, 4>;
        using D64 = hn::FixedTag<int64_t, 2>;
        using V16 = hn::Vec<D16>;
        using V32 = hn::Vec<D32>;

        // Vectors of 16 bits hold two times four channels.
        constexpr size_t PER_VECTOR = 2;
        constexpr size_t GROUP = 4; // shapes in a vector of 32 bits

        HWY_INLINE const int16_t *lanes(const Channels &channels)
        {
            return channels.data();
        }

        HWY_INLINE V16 both(const Channels &channels)
        {
            const hn::Half<D16> half;
            const auto once = hn::LoadU(half, lanes(channels));
            return hn::Combine(D16(), once, once);
        }

        // The sum of the two halves, in both.
        HWY_INLINE V16 folded(V16 v)
        {
            return hn::Add(v, hn::BitCast(D16(), hn::Shuffle1032(hn::BitCast(D32(), v))));
        }

        // The lower halves of two vectors.
        HWY_INLINE V16 lower_halves(V16 low, V16 high)
        {
            const D64 d;
            return hn::BitCast(D16(), hn::InterleaveLower(d, hn::BitCast(d, low), hn::BitCast(d, high)));
        }

        // The samples of one row, two in each vector. Alpha becomes zero.
        struct Row
        {
            V16 left;
            V16 right;
        };

        HWY_INLINE Row load_row(const Samples &samples, size_t cell, size_t row)
        {
            const D8 d8;
            const D16 d16;
            const auto colors = hn::Dup128VecFromValues(
                d8, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0
            );
            auto bytes = hn::Undefined(d8);
            if (samples.coarse)
            {
                const D32 d32;
                const hn::Half<D8> half;
                const uint8_t *from = samples.rgba + ((row / 2) * samples.stride) + (cell * 8);
                const auto two = hn::BitCast(d32, hn::ZeroExtendVector(d8, hn::LoadU(half, from)));
                bytes = hn::BitCast(d8, hn::InterleaveLower(d32, two, two));
            }
            else
            {
                bytes = hn::LoadU(d8, samples.rgba + (row * samples.stride) + (cell * 16));
            }
            bytes = hn::And(bytes, colors);
            return { hn::PromoteLowerTo(d16, bytes), hn::PromoteUpperTo(d16, bytes) };
        }

        template <bool HALVES_ONLY> HWY_INLINE void sum_cell(const Samples &samples, size_t cell, CellSums &out)
        {
            const D16 d16;
            const D32 d32;
            // Columns 0 and 1, then 2 and 3, of the upper and of the lower half.
            V16 left[2] = { hn::Zero(d16), hn::Zero(d16) };
            V16 right[2] = { hn::Zero(d16), hn::Zero(d16) };
            V16 rows[ROWS];
            V32 square = hn::Zero(d32);
            for (size_t row = 0; row < ROWS; row++)
            {
                const Row now = load_row(samples, cell, row);
                const size_t half = row / 4;
                left[half] = hn::Add(left[half], now.left);
                right[half] = hn::Add(right[half], now.right);
                rows[row] = hn::Add(now.left, now.right);
                square = hn::Add(square, hn::WidenMulPairwiseAdd(d32, now.left, now.left));
                square = hn::Add(square, hn::WidenMulPairwiseAdd(d32, now.right, now.right));
            }

            out.square = hn::ReduceSum(d32, square);
            out.unused = 0;
            const V16 columns01 = hn::Add(left[0], left[1]);
            const V16 columns23 = hn::Add(right[0], right[1]);
            if constexpr (HALVES_ONLY)
            {
                const hn::Half<D16> four;
                const V16 left_half = folded(columns01);
                const V16 lower_half = folded(hn::Add(left[1], right[1]));
                hn::StoreU(hn::LowerHalf(left_half), four, out.fore[LEFT_HALF].data());
                hn::StoreU(hn::LowerHalf(lower_half), four, out.fore[LOWER_HALF].data());
                hn::StoreU(hn::LowerHalf(hn::Add(left_half, folded(columns23))), four, out.total.data());
                return;
            }

            V16 shape[SHAPES];
            shape[BLANK] = hn::Zero(d16);
            for (size_t eighths = 1; eighths < ROWS; eighths++)
            {
                shape[eighths] = hn::Add(shape[eighths - 1], folded(rows[ROWS - eighths]));
            }
            const V16 total = hn::Add(shape[7], folded(rows[0]));
            shape[8] = columns01;
            shape[9] = folded(columns01);
            shape[10] = hn::Add(shape[9], columns23);
            shape[11] = folded(left[0]);
            shape[12] = folded(right[0]);
            shape[13] = folded(left[1]);
            shape[14] = folded(right[1]);
            shape[15] = hn::Add(shape[11], shape[14]);
            for (size_t i = 0; i < SHAPES; i += PER_VECTOR)
            {
                hn::StoreU(lower_halves(shape[i], shape[i + 1]), d16, out.fore[i].data());
            }
            hn::StoreU(hn::LowerHalf(total), hn::Half<D16>(), out.total.data());
        }

        // One sum of three channels for each of four shapes, from the products of two vectors.
        HWY_INLINE V32 over_channels(V32 low, V32 high)
        {
            const D32 d;
            return hn::Add(hn::ConcatEven(d, high, low), hn::ConcatOdd(d, high, low));
        }

        HWY_INLINE void fit_cell(const CellSums &sums, const ShapeRules &rules, Fit &out)
        {
            const D16 d16;
            const D32 d32;
            const DF df;
            // Eight times a region's share of the samples is COVERED / 4. The products can pass 16 bits,
            // the differences do not.
            HWY_ALIGN static constexpr int16_t SHARES[SHAPES * 4] = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                                                      4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
                                                                      2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 2, 2, 2, 2,
                                                                      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4 };
            const V16 total = both(sums.total);
            const auto squares = [&](size_t i)
            {
                const V16 fore = hn::LoadU(d16, sums.fore[i].data());
                const V16 apart = hn::Sub(hn::ShiftLeft<3>(fore), hn::Mul(total, hn::Load(d16, SHARES + (i * 4))));
                return hn::WidenMulPairwiseAdd(d32, apart, apart);
            };
            hn::Vec<DF> gains[SHAPES / GROUP];
            auto most = hn::Zero(df);
            for (size_t group = 0; group < SHAPES / GROUP; group++)
            {
                const size_t i = group * GROUP;
                const V32 apart = over_channels(squares(i), squares(i + PER_VECTOR));
                gains[group] = hn::Mul(hn::ConvertTo(df, apart), hn::LoadU(df, rules.gain.data() + i));
                hn::StoreU(gains[group], df, out.gains.data() + i);
                most = hn::Max(most, gains[group]);
            }
            out.shape = BLANK;
            const float best = hn::ReduceMax(df, most);
            if (best > 0.0F)
            {
                const auto wanted = hn::Set(df, best);
                for (size_t group = 0; group < SHAPES / GROUP; group++)
                {
                    const intptr_t lane = hn::FindFirstTrue(df, hn::Eq(gains[group], wanted));
                    if (lane >= 0)
                    {
                        out.shape = static_cast<int32_t>((group * GROUP) + static_cast<size_t>(lane));
                        return;
                    }
                }
            }
        }
#else
        template <bool HALVES_ONLY> void sum_cell(const Samples &samples, size_t cell, CellSums &out)
        {
            int32_t row_sums[ROWS][3] = {};
            int32_t quarter[2][COLUMNS][3] = {}; // columns of the upper and of the lower half
            int32_t square = 0;
            const size_t shrink = samples.coarse ? 2 : 1;
            for (size_t row = 0; row < ROWS; row++)
            {
                const uint8_t *from =
                    samples.rgba + ((row / shrink) * samples.stride) + (cell * (COLUMNS / shrink) * 4);
                for (size_t column = 0; column < COLUMNS; column++)
                {
                    for (size_t channel = 0; channel < 3; channel++)
                    {
                        const int32_t value = from[((column / shrink) * 4) + channel];
                        row_sums[row][channel] += value;
                        quarter[row / 4][column][channel] += value;
                        square += value * value;
                    }
                }
            }
            for (size_t channel = 0; channel < 4; channel++)
            {
                if (channel == 3)
                {
                    for (Channels &fore : out.fore)
                    {
                        fore[channel] = 0;
                    }
                    out.total[channel] = 0;
                    continue;
                }
                const auto set = [&](size_t shape, int32_t value)
                {
                    out.fore[shape][channel] = static_cast<int16_t>(value);
                    return value;
                };
                int32_t lower = set(BLANK, 0);
                for (size_t eighths = 1; eighths < ROWS; eighths++)
                {
                    lower = set(eighths, lower + row_sums[ROWS - eighths][channel]);
                }
                out.total[channel] = static_cast<int16_t>(lower + row_sums[0][channel]);
                const auto columns = [&](size_t half, size_t from, size_t to)
                {
                    int32_t part = 0;
                    for (size_t column = from; column < to; column++)
                    {
                        part += quarter[half][column][channel];
                    }
                    return part;
                };
                for (size_t quarters = 1; quarters < COLUMNS; quarters++)
                {
                    set(7 + quarters, columns(0, 0, quarters) + columns(1, 0, quarters));
                }
                const int32_t top_left = set(11, columns(0, 0, 2));
                set(12, columns(0, 2, 4));
                set(13, columns(1, 0, 2));
                const int32_t bottom_right = set(14, columns(1, 2, 4));
                set(15, top_left + bottom_right);
            }
            out.square = square;
            out.unused = 0;
        }
#endif

        void fit_half(const CellSums &sums, const ShapeRules &rules, Fit &out)
        {
            const float lower = gain(sums, LOWER_HALF, rules);
            const float left = gain(sums, LEFT_HALF, rules);
            out.gains[LOWER_HALF] = lower;
            out.gains[LEFT_HALF] = left;
            const int32_t better = lower >= left ? LOWER_HALF : LEFT_HALF;
            out.shape = std::max(lower, left) > 0.0F ? better : BLANK;
        }

#if HWY_MAX_BYTES < 16
        void fit_cell(const CellSums &sums, const ShapeRules &rules, Fit &out)
        {
            out.shape = BLANK;
            float most = 0.0F;
            for (uint32_t i = 0; i < rules.count; i++)
            {
                const uint8_t shape = rules.shapes[i];
                const float saved = gain(sums, shape, rules);
                out.gains[shape] = saved;
                if (saved > most)
                {
                    most = saved;
                    out.shape = shape;
                }
            }
        }
#endif

        // Against the error in the background color alone, a shape changes it by
        // COVERED * (fore² - back²) - 2 * (fore - back) * fore's sum, and its complement against that in the
        // foreground color by the same with the other sign.
        struct Difference
        {
            Channels apart{};       // twice fore - back
            int32_t per_sample = 0; // fore² - back²
        };

        Difference difference_of(const Pair &colors)
        {
            Difference difference;
            for (size_t channel = 0; channel < 4; channel++)
            {
                difference.apart[channel] = static_cast<int16_t>(2 * (colors.fore[channel] - colors.back[channel]));
            }
            difference.per_sample = dot(colors.fore, colors.fore) - dot(colors.back, colors.back);
            return difference;
        }

        int32_t flat_error(const CellSums &sums, const Channels &color)
        {
            return sums.square - (2 * dot(color, sums.total)) + (SAMPLES * dot(color, color));
        }

#if HWY_MAX_BYTES >= 16
        // A number for each shape.
        struct PerShape
        {
            V32 lanes[SHAPES / GROUP];
        };

        // `per_sample` for each sample a shape covers.
        HWY_INLINE PerShape over_covered(int32_t per_sample)
        {
            const D32 d32;
            PerShape changes{};
            for (size_t group = 0; group < SHAPES / GROUP; group++)
            {
                const V32 covered = hn::PromoteTo(d32, hn::LoadU(hn::Rebind<uint8_t, D32>(), &COVERED[group * GROUP]));
                changes.lanes[group] = hn::Mul(covered, hn::Set(d32, per_sample));
            }
            return changes;
        }

        HWY_INLINE PerShape changes_of(const CellSums &sums, const Difference &difference, const PerShape &covered)
        {
            const D16 d16;
            const D32 d32;
            const V16 apart = both(difference.apart);
            const auto products = [&](size_t i)
            { return hn::WidenMulPairwiseAdd(d32, hn::LoadU(d16, sums.fore[i].data()), apart); };
            PerShape changes = covered;
            for (size_t group = 0; group < SHAPES / GROUP; group++)
            {
                const size_t i = group * GROUP;
                changes.lanes[group] =
                    hn::Sub(covered.lanes[group], over_channels(products(i), products(i + PER_VECTOR)));
            }
            return changes;
        }

        HWY_INLINE PerShape negated(PerShape changes)
        {
            for (V32 &group : changes.lanes)
            {
                group = hn::Neg(group);
            }
            return changes;
        }

        HWY_INLINE Match least_error(
            int32_t back, int32_t fore, const PerShape &changes, const ShapeRules &rules, int32_t character_cost
        )
        {
            const D32 d32;
            const V32 from_back = hn::Set(d32, back);
            const V32 from_fore = hn::Set(d32, fore);
            const auto own = [&](size_t group)
            {
                const V32 rule = hn::LoadU(d32, rules.own.data() + (group * GROUP));
                return hn::Add(hn::Add(from_back, changes.lanes[group]), rule);
            };
            const auto mirrored = [&](size_t group)
            {
                const V32 rule = hn::LoadU(d32, rules.mirrored.data() + (group * GROUP));
                return hn::Add(hn::Sub(from_fore, changes.lanes[group]), rule);
            };
            const int32_t blank = back - character_cost;
            V32 least = hn::Set(d32, blank);
            for (size_t group = 0; group < SHAPES / GROUP; group++)
            {
                least = hn::Min(least, hn::Min(own(group), mirrored(group)));
            }
            const int32_t found = hn::ReduceMin(d32, least);
            if (found == blank)
            {
                return { .shape = BLANK, .error = back };
            }
            const V32 wanted = hn::Set(d32, found);
            const auto find = [&](const auto &errors, int32_t first) -> int32_t
            {
                for (size_t group = 0; group < SHAPES / GROUP; group++)
                {
                    if (const intptr_t lane = hn::FindFirstTrue(d32, hn::Eq(errors(group), wanted)); lane >= 0)
                    {
                        return first + static_cast<int32_t>((group * GROUP) + static_cast<size_t>(lane));
                    }
                }
                return -1;
            };
            const int32_t shape = find(own, 0);
            return { .shape = shape >= 0 ? shape : find(mirrored, MIRROR), .error = found };
        }
#else
        using PerShape = std::array<int32_t, SHAPES>;

        PerShape over_covered(int32_t per_sample)
        {
            PerShape changes{};
            for (size_t shape = 0; shape < SHAPES; shape++)
            {
                changes[shape] = COVERED[shape] * per_sample;
            }
            return changes;
        }

        PerShape negated(PerShape changes)
        {
            for (size_t shape = 0; shape < SHAPES; shape++)
            {
                changes[shape] = -changes[shape];
            }
            return changes;
        }

        PerShape changes_of(const CellSums &sums, const Difference &difference, const PerShape &covered)
        {
            PerShape changes;
            for (size_t shape = 0; shape < SHAPES; shape++)
            {
                changes[shape] = covered[shape] - dot(difference.apart, sums.fore[shape]);
            }
            return changes;
        }

        Match least_error(
            int32_t back, int32_t fore, const PerShape &changes, const ShapeRules &rules, int32_t character_cost
        )
        {
            Match best{ .shape = BLANK, .error = back - character_cost };
            for (int32_t shape = 0; shape < 2 * SHAPES; shape++)
            {
                const auto kind = static_cast<size_t>(shape % MIRROR);
                const int32_t error = shape < MIRROR ? back + changes[kind] + rules.own[kind]
                                                     : fore - changes[kind] + rules.mirrored[kind];
                if (error < best.error)
                {
                    best = { .shape = shape, .error = error };
                }
            }
            return best.shape == BLANK ? Match{ .shape = BLANK, .error = back } : best;
        }
#endif

        void match(
            const CellSums *sums,
            size_t cells,
            const ShapeRules &rules,
            const Pair &colors,
            int32_t character_cost,
            Match *out,
            Match *swapped
        ) noexcept
        {
            if (rules.halves_only)
            {
                for (size_t cell = 0; cell < cells; cell++)
                {
                    out[cell] = match_half(sums[cell], colors, character_cost);
                    if (swapped != nullptr)
                    {
                        const Pair other{ .fore = colors.back, .back = colors.fore };
                        swapped[cell] = match_half(sums[cell], other, character_cost);
                    }
                }
                return;
            }
            const Difference difference = difference_of(colors);
            const PerShape whole = over_covered(difference.per_sample);
            for (size_t cell = 0; cell < cells; cell++)
            {
                // With none of the cell in the foreground color, and with all of it.
                const int32_t none = flat_error(sums[cell], colors.back);
                const int32_t all = flat_error(sums[cell], colors.fore);
                const PerShape changes = changes_of(sums[cell], difference, whole);
                out[cell] = least_error(none, all, changes, rules, character_cost);
                if (swapped != nullptr)
                {
                    swapped[cell] = least_error(all, none, negated(changes), rules, character_cost);
                }
            }
        }

        template <bool HALVES_ONLY> void sum(const Samples &samples, size_t cells, CellSums *out) noexcept
        {
            for (size_t cell = 0; cell < cells; cell++)
            {
                sum_cell<HALVES_ONLY>(samples, cell, out[cell]);
            }
        }

        void fit(const CellSums *sums, size_t cells, const ShapeRules &rules, Fit *out) noexcept
        {
            for (size_t cell = 0; cell < cells; cell++)
            {
                if (rules.halves_only)
                {
                    fit_half(sums[cell], rules, out[cell]);
                }
                else
                {
                    fit_cell(sums[cell], rules, out[cell]);
                }
            }
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    Kernels level_kernels()
    {
        return { .sum = &sum<false>, .sum_halves = &sum<true>, .fit = &fit, .match = &match };
    }
} // namespace blocks::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace blocks
{
    HWY_EXPORT(level_kernels);

    Kernels dispatched_kernels()
    {
        return HWY_DYNAMIC_DISPATCH(level_kernels)();
    }

    ShapeRules shape_rules(const Characters &characters) noexcept
    {
        // Above any error, and still far from overflow when one is added.
        constexpr int32_t FORBIDDEN = 0x20000000;
        ShapeRules rules{ .halves_only = true };
        for (size_t shape = 0; shape < SHAPES; shape++)
        {
            const bool own = shape != BLANK && characters[shape] != 0;
            const bool mirrored = shape != BLANK && characters[shape + MIRROR] != 0;
            rules.own[shape] = own ? 0 : FORBIDDEN;
            rules.mirrored[shape] = mirrored ? 0 : FORBIDDEN;
            if (own)
            {
                rules.shapes[rules.count] = static_cast<uint8_t>(shape);
                rules.count++;
            }
            const int eighths = COVERED[shape] / 4;
            rules.gain[shape] = own ? 1.0F / static_cast<float>(SAMPLES * eighths * (8 - eighths)) : 0.0F;
            rules.halves_only = rules.halves_only && !mirrored && (!own || shape == LOWER_HALF || shape == LEFT_HALF);
        }
        return rules;
    }
} // namespace blocks
#endif
