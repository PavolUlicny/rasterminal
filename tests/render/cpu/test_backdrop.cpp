#include "tests/test.h"

#include "src/prep/material.h"
#include "src/render/backdrop.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "tests/render/cpu/backdrop_checks.h"
#include "tests/render/cpu/mip_chain.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
    using render::BackdropLevel;
    using render::cpu::Kernels;
    using render::cpu::checks::backdrop_ops_at;
    using render::cpu::checks::BackdropOps;
    using render::cpu::checks::build_mip;
    using Texel = std::array<float, 6>; // radiance, then transmittance

    // A full chain over a width x height level 0 in a buffer of its own size.
    struct Chain
    {
        render::BackdropLayout layout;
        std::vector<uint32_t> texels;

        Chain(uint32_t width, uint32_t height)
            : layout(
                  render::backdrop_layout(width, height, width, height, render::backdrop_chain_top(width, height) + 1)
              ),
              texels(static_cast<size_t>(layout.texels) * 2, 0)
        {
        }

        [[nodiscard]] uint32_t top() const { return layout.count - 1; }

        void put(const BackdropOps &ops, uint32_t level, uint32_t x, uint32_t y, const Texel &t)
        {
            const BackdropLevel &l = layout.levels[level];
            ops.pack(t.data(), t.data() + 3, texels.data() + (2 * (size_t{ l.offset } + (size_t{ y } * l.stride) + x)));
        }

        // A texel as it decodes: a sample at its center on its own level.
        [[nodiscard]] Texel at(const BackdropOps &ops, uint32_t level, uint32_t x, uint32_t y) const
        {
            const float scale = std::ldexp(1.0f, static_cast<int>(level));
            const float half = (scale - 1.0f) * 0.5f;
            return sample(
                ops, (static_cast<float>(x) * scale) + half, (static_cast<float>(y) * scale) + half,
                static_cast<float>(level)
            );
        }

        [[nodiscard]] Texel sample(const BackdropOps &ops, float x, float y, float lod, uint32_t top_level) const
        {
            Texel out{};
            ops.sample(texels.data(), layout.levels.data(), top_level, x, y, lod, out.data());
            return out;
        }

        [[nodiscard]] Texel sample(const BackdropOps &ops, float x, float y, float lod) const
        {
            return sample(ops, x, y, lod, top());
        }

        void build_mips(const Kernels &level, uint32_t rows = 8)
        {
            for (uint32_t k = 1; k <= top(); ++k)
            {
                build_mip(level, texels.data(), layout, k, rows);
            }
        }
    };

    std::string where(const Kernels &level, const std::string &what)
    {
        return std::string(render::cpu::level_name(level)) + ": " + what;
    }

    // Distinct radiance over several orders of magnitude and transmittance in [0, 1].
    Texel pattern(uint32_t x, uint32_t y)
    {
        const auto i = static_cast<float>((x * 7) + (y * 13));
        return { std::exp2(std::fmod(i * 0.37f, 9.0f) - 3.0f),
                 std::fmod(i * 0.61f, 5.0f),
                 0.25f,
                 std::fmod(i * 0.29f, 1.0f),
                 1.0f - std::fmod(i * 0.17f, 1.0f),
                 0.5f };
    }

    bool near(const Texel &a, const Texel &b, float tolerance)
    {
        for (size_t c = 0; c < a.size(); ++c)
        {
            if (!(std::abs(a[c] - b[c]) <= tolerance * std::max(1.0f, std::abs(b[c]))))
            {
                return false;
            }
        }
        return true;
    }
} // namespace

TEST(backdrop, chain_top_and_layout)
{
    ASSERT_EQ(render::backdrop_chain_top(160, 90), 7U);
    ASSERT_EQ(render::backdrop_chain_top(1024, 576), 10U);
    ASSERT_EQ(render::backdrop_chain_top(3840, 2160), 11U);
    ASSERT_EQ(render::backdrop_chain_top(1, 1), 0U);
    ASSERT_EQ(render::backdrop_chain_top(5, 3), 2U);
    ASSERT_EQ(render::backdrop_chain_top(1, 9), 3U);
    // A 5 x 3 frame in an 8 x 6 capacity: the levels sit where the capacity's chain puts them.
    const render::BackdropLayout l = render::backdrop_layout(5, 3, 8, 6, 3);
    ASSERT_EQ(l.count, 3U);
    ASSERT_EQ(l.texels, uint64_t{ 62 });
    const std::array<BackdropLevel, 3> want = { {
        { .offset = 0, .width = 5, .height = 3, .stride = 8 },
        { .offset = 48, .width = 2, .height = 1, .stride = 4 },
        { .offset = 60, .width = 1, .height = 1, .stride = 2 },
    } };
    for (size_t k = 0; k < want.size(); ++k)
    {
        ASSERT_EQ(l.levels[k].offset, want[k].offset);
        ASSERT_EQ(l.levels[k].width, want[k].width);
        ASSERT_EQ(l.levels[k].height, want[k].height);
        ASSERT_EQ(l.levels[k].stride, want[k].stride);
    }
}

TEST(backdrop, width_scale)
{
    ASSERT_EQ(render::backdrop_width_scale(160), 0.15625f);
    ASSERT_EQ(render::backdrop_width_scale(1024), 1.0f);
    ASSERT_EQ(render::backdrop_width_scale(3840), 3.75f);
    // A 1 x 1 backdrop has no level to blur into.
    ASSERT_EQ(render::backdrop_r_min(render::backdrop_width_scale(1), 0), 256U);
}

// Codes round half up in float and clamp to [0, 1], with NaN at 0 as saturate gives on the GPU.
TEST(backdrop, code_rounding)
{
    ASSERT_EQ(render::backdrop_code(0.0f), 0U);
    ASSERT_EQ(render::backdrop_code(1.0f), 255U);
    ASSERT_EQ(render::backdrop_code(2.0f), 255U);
    ASSERT_EQ(render::backdrop_code(-1.0f), 0U);
    ASSERT_EQ(render::backdrop_code(std::nanf("")), 0U);
    ASSERT_EQ(render::backdrop_code(10.4f / 255.0f), 10U);
    ASSERT_EQ(render::backdrop_code(10.6f / 255.0f), 11U);
}

TEST(backdrop, plan)
{
    const auto facts = [](bool volume, float max_blur)
    { return prep::TransmissionFacts{ .present = true, .volume = volume, .max_blur = max_blur }; };
    // Nothing that can refract plans nothing, not even the chain.
    const render::BackdropPlan none = render::plan_backdrop(facts(false, 0.0f), true, 1024, 576);
    ASSERT_FALSE(none.refract);
    ASSERT_EQ(none.chain_top, 0U);
    ASSERT_EQ(none.r_min, 256U);

    // At 1024 wide r_min is 10: a largest blur one code below it builds no backdrop.
    const render::BackdropPlan below = render::plan_backdrop(facts(false, 9.0f / 255.0f), true, 1024, 576);
    ASSERT_FALSE(below.refract);
    ASSERT_EQ(below.r_min, 10U);
    const render::BackdropPlan at = render::plan_backdrop(facts(false, 10.0f / 255.0f), true, 1024, 576);
    ASSERT_TRUE(at.refract);
    ASSERT_EQ(at.chain_top, 10U);
    ASSERT_EQ(at.built_top, 1U);
    ASSERT_EQ(render::plan_backdrop(facts(false, 1.0f), true, 1024, 576).built_top, 10U);

    // A volume refracts without blur, from level 0 alone.
    const render::BackdropPlan volume = render::plan_backdrop(facts(true, 0.0f), true, 1024, 576);
    ASSERT_TRUE(volume.refract);
    ASSERT_EQ(volume.built_top, 0U);

    // Dispersion blurs along the spectrum, whatever the roughness.
    prep::TransmissionFacts split = facts(true, 0.0f);
    split.dispersion = true;
    ASSERT_EQ(render::plan_backdrop(split, true, 1024, 576).built_top, 10U);

    // A 1 x 1 frame has no level to blur into, so only a volume refracts there.
    ASSERT_FALSE(render::plan_backdrop(facts(false, 1.0f), true, 1, 1).refract);
    const render::BackdropPlan single = render::plan_backdrop(facts(true, 1.0f), true, 1, 1);
    ASSERT_TRUE(single.refract);
    ASSERT_EQ(single.chain_top, 0U);
    ASSERT_EQ(single.built_top, 0U);

    // Without textures the roughness factor alone blurs, which a dark roughness map had lowered.
    prep::TransmissionFacts mapped = facts(false, 0.0f);
    mapped.max_untextured_blur = 1.0f;
    ASSERT_FALSE(render::plan_backdrop(mapped, true, 1024, 576).refract);
    ASSERT_EQ(render::plan_backdrop(mapped, false, 1024, 576).built_top, 10U);
}

TEST(backdrop, tent_reaches_the_last_row_and_column_of_odd_levels)
{
    // A bright texel in the far corner of a 5 x 3 level: the 2 x 1 level above takes 1/64 of it
    // into its last texel through the outer taps, and the 1 x 1 top half of that.
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const BackdropOps &ops = backdrop_ops_at(*level);
        Chain c(5, 3);
        c.put(ops, 0, 4, 2, { 64.0f, 64.0f, 64.0f, 1.0f, 1.0f, 1.0f });
        c.build_mips(*level);
        const float code = std::floor((1023.0f / 64.0f) + 0.5f) / 1023.0f;
        const Texel first = c.at(ops, 1, 0, 0);
        const Texel last = c.at(ops, 1, 1, 0);
        const Texel top = c.at(ops, 2, 0, 0);
        ASSERT_TRUE(near(first, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, 0.0f));
        if (!near(last, { 1.0f, 1.0f, 1.0f, code, code, code }, 1e-6f))
        {
            ASSERT_FAIL(where(*level, "level 1's last texel"));
        }
        if (!near(top, { 0.5f, 0.5f, 0.5f, 0.5f * code, 0.5f * code, 0.5f * code }, 0.5f / 1023.0f))
        {
            ASSERT_FAIL(where(*level, "the top texel"));
        }
    }
}

TEST(backdrop, tent_matches_a_double_reference_on_odd_and_one_texel_levels)
{
    // Each level against the tent of the level below as it decodes, computed in double: within half
    // a step of the packing plus the float sums.
    const std::array<std::array<uint32_t, 2>, 7> sizes = {
        { { 5, 3 }, { 7, 5 }, { 1, 5 }, { 3, 1 }, { 9, 9 }, { 2, 7 }, { 35, 19 } }
    };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const BackdropOps &ops = backdrop_ops_at(*level);
        for (const std::array<uint32_t, 2> &size : sizes)
        {
            Chain c(size[0], size[1]);
            for (uint32_t y = 0; y < size[1]; ++y)
            {
                for (uint32_t x = 0; x < size[0]; ++x)
                {
                    c.put(ops, 0, x, y, pattern(x, y));
                }
            }
            c.build_mips(*level);
            for (uint32_t k = 1; k <= c.top(); ++k)
            {
                const BackdropLevel &source = c.layout.levels[k - 1];
                const BackdropLevel &target = c.layout.levels[k];
                for (uint32_t y = 0; y < target.height; ++y)
                {
                    for (uint32_t x = 0; x < target.width; ++x)
                    {
                        std::array<double, 6> want{};
                        constexpr std::array<double, 4> weights = { 1.0, 3.0, 3.0, 1.0 };
                        for (uint32_t i = 0; i < 4; ++i)
                        {
                            for (uint32_t j = 0; j < 4; ++j)
                            {
                                const uint32_t sx = std::min(std::max((2 * x) + i, 1U) - 1, source.width - 1);
                                const uint32_t sy = std::min(std::max((2 * y) + j, 1U) - 1, source.height - 1);
                                const Texel t = c.at(ops, k - 1, sx, sy);
                                for (size_t ch = 0; ch < 6; ++ch)
                                {
                                    want[ch] += weights[i] * weights[j] * static_cast<double>(t[ch]) / 64.0;
                                }
                            }
                        }
                        const Texel got = c.at(ops, k, x, y);
                        const double largest = std::max({ want[0], want[1], want[2] });
                        for (size_t ch = 0; ch < 6; ++ch)
                        {
                            const double bound = ch < 3 ? std::max(largest / 511.5, 0x1.0p-25) + (1e-6 * largest)
                                                        : (0.5 / 1023.0) + 1e-6;
                            if (!(std::abs(static_cast<double>(got[ch]) - want[ch]) <= bound))
                            {
                                ASSERT_FAIL(where(
                                    *level, std::to_string(size[0]) + " x " + std::to_string(size[1]) + " level " +
                                                std::to_string(k) + " texel " + std::to_string(x) + ", " +
                                                std::to_string(y) + " channel " + std::to_string(ch) + ": got " +
                                                std::to_string(got[ch]) + ", want " + std::to_string(want[ch])
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(backdrop, mip_rows_do_not_depend_on_the_split)
{
    // Widths on both sides of whole vectors, and rows shared between calls.
    const std::array<std::array<uint32_t, 2>, 4> sizes = { { { 35, 19 }, { 64, 6 }, { 49, 40 }, { 33, 33 } } };
    for (const std::array<uint32_t, 2> &size : sizes)
    {
        std::vector<uint32_t> want;
        for (const Kernels *level : render::cpu::available_kernels())
        {
            const BackdropOps &ops = backdrop_ops_at(*level);
            Chain c(size[0], size[1]);
            for (uint32_t y = 0; y < size[1]; ++y)
            {
                for (uint32_t x = 0; x < size[0]; ++x)
                {
                    c.put(ops, 0, x, y, pattern(x, y));
                }
            }
            for (const uint32_t rows : { size[1], 1U, 3U })
            {
                c.build_mips(*level, rows);
                if (want.empty())
                {
                    want = c.texels;
                }
                if (c.texels != want)
                {
                    ASSERT_FAIL(where(*level, std::to_string(size[0]) + " wide, rows a call: " + std::to_string(rows)));
                }
            }
        }
    }
}

TEST(backdrop, sample_at_level_boundaries)
{
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const BackdropOps &ops = backdrop_ops_at(*level);
        Chain c(7, 5);
        for (uint32_t y = 0; y < 5; ++y)
        {
            for (uint32_t x = 0; x < 7; ++x)
            {
                c.put(ops, 0, x, y, pattern(x, y));
            }
        }
        c.build_mips(*level);
        ASSERT_EQ(c.top(), 2U);
        const Texel level0 = c.sample(ops, 2.25f, 1.5f, 0.0f);
        const Texel level1 = c.sample(ops, 2.25f, 1.5f, 1.0f);
        const Texel level2 = c.sample(ops, 2.25f, 1.5f, 2.0f);
        // A whole lod reads its level alone. (2.25, 1.5) is (0.875, 0.5) on level 1's texel grid,
        // and anywhere on the 1 x 1 level 2.
        Texel bilinear{};
        const Texel c00 = c.at(ops, 1, 0, 0);
        const Texel c10 = c.at(ops, 1, 1, 0);
        const Texel c01 = c.at(ops, 1, 0, 1);
        const Texel c11 = c.at(ops, 1, 1, 1);
        for (size_t ch = 0; ch < bilinear.size(); ++ch)
        {
            const float top = c00[ch] + ((c10[ch] - c00[ch]) * 0.875f);
            const float bottom = c01[ch] + ((c11[ch] - c01[ch]) * 0.875f);
            bilinear[ch] = top + ((bottom - top) * 0.5f);
        }
        ASSERT_TRUE(near(level1, bilinear, 1e-6f));
        ASSERT_TRUE(near(level2, c.at(ops, 2, 0, 0), 0.0f));
        // The lod clamps to [0, top].
        ASSERT_TRUE(near(c.sample(ops, 2.25f, 1.5f, -1.0f), level0, 0.0f));
        ASSERT_TRUE(near(c.sample(ops, 2.25f, 1.5f, 5.0f), level2, 0.0f));
        // Between levels, a linear mix.
        const Texel quarter = c.sample(ops, 2.25f, 1.5f, 1.25f);
        Texel mix{};
        for (size_t ch = 0; ch < mix.size(); ++ch)
        {
            mix[ch] = level1[ch] + ((level2[ch] - level1[ch]) * 0.25f);
        }
        ASSERT_TRUE(near(quarter, mix, 1e-6f));
        // With only level 0 built, no lod reads past it.
        ASSERT_TRUE(near(c.sample(ops, 2.25f, 1.5f, 3.0f, 0), level0, 0.0f));
        ASSERT_TRUE(near(c.sample(ops, 2.25f, 1.5f, 0.5f, 0), level0, 0.0f));
        // Positions past the image clamp to its edge texels.
        ASSERT_TRUE(near(c.sample(ops, -5.0f, -5.0f, 0.0f), c.at(ops, 0, 0, 0), 0.0f));
        ASSERT_TRUE(near(c.sample(ops, 100.0f, 100.0f, 1.0f), c.at(ops, 1, 2, 1), 0.0f));
    }
}

TEST(backdrop, sample_reaches_a_bright_texel_at_the_far_edge_of_an_odd_level)
{
    // Level 1 of a 7 x 5 chain is 3 x 2 and lines up with level 0's first 6 x 4 pixels only.
    // Positions past its last texel centers clamp to them, so a bright last texel reaches level
    // 0's far row and column at full value.
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const BackdropOps &ops = backdrop_ops_at(*level);
        Chain c(7, 5);
        c.put(ops, 1, 2, 1, { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f });
        const auto radiance = [&](float x, float y) { return c.sample(ops, x, y, 1.0f)[0]; };
        ASSERT_EQ(radiance(6.0f, 4.0f), 1.0f);
        ASSERT_EQ(radiance(5.0f, 3.0f), 1.0f);
        ASSERT_EQ(radiance(4.0f, 4.0f), 0.75f);
        ASSERT_EQ(radiance(6.0f, 2.0f), 0.75f);
        ASSERT_EQ(radiance(4.0f, 2.0f), 0.5625f);
        ASSERT_EQ(radiance(0.0f, 0.0f), 0.0f);
    }
}
