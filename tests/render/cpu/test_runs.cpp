#include "tests/random.h"
#include "tests/render/cpu/backdrop_checks.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/cpu/test_arena.h"
#include "tests/test.h"

#include "src/prep/material.h"
#include "src/render/backdrop.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    using prep::BlendMode;
    using render::cpu::FragmentPlane;
    using render::cpu::Kernels;
    using render::cpu::Plane;
    using render::cpu::PLANES;
    using render::cpu::Resolve;
    using render::cpu::TILE_PIXELS;
    using render::cpu::TILE_SIZE;
    using render::cpu::checks::TestArena;
    using Color = std::array<double, 3>;
    namespace ref = shared_math_cases::reference;

    // A tile at the right edge of a frame that ends COLUMNS pixels into it.
    constexpr uint32_t TILE_X = 32;
    constexpr uint32_t COLUMNS = 20;
    constexpr uint32_t WIDTH = TILE_X + COLUMNS;
    constexpr uint32_t R_MIN = 100;

    struct Fragment
    {
        float depth = 0.0f;
        uint32_t instance = 0;
        uint32_t primitive = 0;
        BlendMode mode = BlendMode::Blend;
        std::array<float, render::cpu::FRAGMENT_PLANES> values{};

        [[nodiscard]] double at(FragmentPlane plane) const
        {
            return static_cast<double>(values.at(static_cast<size_t>(plane)));
        }
        [[nodiscard]] Color color(FragmentPlane first) const
        {
            const auto p = static_cast<size_t>(first);
            return { static_cast<double>(values.at(p)), static_cast<double>(values.at(p + 1)),
                     static_cast<double>(values.at(p + 2)) };
        }
    };

    // A level-0 backdrop whose texels and transmittance pack exactly, and which holds content in
    // front of every fragment at some pixels.
    struct TestBackdrop
    {
        std::vector<uint32_t> texels;
        std::vector<Color> radiance;
        std::vector<Color> transmittance;
        std::vector<float> depth;
        std::vector<float> refracting;
        render::cpu::Backdrop view;

        explicit TestBackdrop(std::mt19937 &random)
            : texels(size_t{ 2 } * WIDTH * TILE_SIZE), depth(size_t{ WIDTH } * TILE_SIZE), refracting(depth.size())
        {
            const auto &ops = render::cpu::checks::backdrop_ops_at(*render::cpu::available_kernels().front());
            for (size_t i = 0; i < depth.size(); ++i)
            {
                std::array<float, 3> l{};
                std::array<float, 3> t{};
                for (size_t c = 0; c < 3; ++c)
                {
                    l.at(c) = static_cast<float>(256U + (random() % 256U)) / 256.0f;
                    t.at(c) = static_cast<float>(random() % 1024U) / 1023.0f;
                }
                ops.pack(l.data(), t.data(), texels.data() + (2 * i));
                radiance.push_back({ static_cast<double>(l[0]), static_cast<double>(l[1]), static_cast<double>(l[2]) });
                transmittance.push_back({ static_cast<double>(t[0]), static_cast<double>(t[1]),
                                          static_cast<double>(t[2]) });
                depth.at(i) = random() % 4U == 0 ? 0.999f : 0.0f;
            }
            view.texels = texels.data();
            view.depth = depth.data();
            view.refracting_depth = refracting.data();
            view.depth_stride = WIDTH;
            view.levels[0] = { .offset = 0, .width = WIDTH, .height = TILE_SIZE, .stride = WIDTH };
            // View depth 0.01 / depth.
            view.guard = { .terms = { 0.0f, 0.01f, 1.0f, 0.0f }, .eps_scale = 1e-3f, .eps_offset = 0.0f };
            view.width_scale = render::backdrop_width_scale(WIDTH);
            view.r_min = R_MIN;
        }
    };

    // Random runs over the tile's rows [first_row, end_row), and the fragments each pixel gets.
    // Depths come from few values, so pixels tie, and slope across a run, so runs interleave.
    struct Case
    {
        TestArena arena{ TILE_PIXELS * 64, render::cpu::TILE_GROUPS * 64, render::cpu::FRAGMENT_PLANES, NAN };
        std::vector<std::vector<Fragment>> pixels{ TILE_PIXELS };

        Case(std::mt19937 &random, uint32_t first_row, uint32_t end_row)
        {
            const auto unit = [&random] { return static_cast<float>(random() % 256U) / 255.0f; };
            constexpr uint32_t groups_across = TILE_SIZE / render::cpu::RUN_PIXELS;
            std::vector<uint32_t> groups;
            for (uint32_t g = first_row * groups_across; g < end_row * groups_across; ++g)
            {
                if ((g % groups_across) * render::cpu::RUN_PIXELS < COLUMNS)
                {
                    // Up to 40 runs, past what the resolve sorts by insertion.
                    groups.insert(groups.end(), random() % 5U == 0 ? 40 : random() % 6U, g);
                }
            }
            std::ranges::shuffle(groups, random);
            render::cpu::FragmentArena &out = arena.arena;
            out.row_begin = first_row;
            out.row_end = end_row;
            uint32_t primitive = 0;
            for (const uint32_t group : groups)
            {
                const uint32_t left = (group % groups_across) * render::cpu::RUN_PIXELS;
                uint32_t mask = random_below(random, 3) == 0 ? 0xFFU : random_below(random, 255) + 1;
                mask &= COLUMNS - left < render::cpu::RUN_PIXELS ? (1U << (COLUMNS - left)) - 1 : 0xFFU;
                if (mask == 0)
                {
                    continue;
                }
                Fragment f;
                f.instance = random_below(random, 4);
                f.mode = static_cast<BlendMode>(random() % 4U);
                // Its low bits are out of order with the runs', and no two runs share one.
                f.primitive = (primitive++ * 73U) % 4096U;
                const float base = 0.1f + (0.1f * static_cast<float>(random() % 6U));
                const float slope = 0.02f * static_cast<float>(static_cast<int32_t>(random() % 3U) - 1);
                out.runs[out.kept_runs++] = { .instance = f.instance,
                                              .primitive = f.primitive | (static_cast<uint32_t>(f.mode)
                                                                          << render::cpu::BLEND_MODE_SHIFT),
                                              .first = out.kept,
                                              .group = static_cast<uint16_t>(group),
                                              .mask = static_cast<uint16_t>(mask) };
                for (; mask != 0; mask &= mask - 1)
                {
                    const auto lane = static_cast<uint32_t>(std::countr_zero(mask));
                    f.depth = base + (slope * static_cast<float>(lane));
                    f.values = { f.depth, 2.0f * unit(), 2.0f * unit(), 2.0f * unit(), unit(), unit(), unit(), unit() };
                    float &alpha = f.values.at(static_cast<size_t>(FragmentPlane::Alpha));
                    const uint32_t kind = random() % 8U;
                    alpha = kind == 0 ? 0.0f : alpha;
                    alpha = kind == 1 ? 1.0f : alpha;
                    if (f.mode == BlendMode::Transmission)
                    {
                        alpha = kind == 2 ? render::cpu::NO_FRAGMENT : alpha;
                        const auto shift = [&random]
                        { return static_cast<float>(static_cast<int32_t>(random() % 9U) - 4); };
                        const bool shifts = random() % 2U == 0;
                        f.values.at(static_cast<size_t>(FragmentPlane::OffsetX)) = shifts ? shift() : 0.03125f;
                        f.values.at(static_cast<size_t>(FragmentPlane::OffsetY)) = shifts ? shift() : 0.0f;
                        f.values.at(static_cast<size_t>(FragmentPlane::Blur)) =
                            static_cast<float>(random() % 4U == 0 ? R_MIN + (random() % 3U) : random() % R_MIN);
                        // Spreads up to 8 pixels, a third of them none. The factor keeps samples off the halfway
                        // points between pixels, where rounding picks the depth.
                        const float spread = random() % 3U == 0 ? 0.0f : 1.0f;
                        for (const FragmentPlane plane :
                             { FragmentPlane::RedX, FragmentPlane::RedY, FragmentPlane::BlueX, FragmentPlane::BlueY })
                        {
                            f.values.at(static_cast<size_t>(plane)) = spread * 0.7183f * shift();
                        }
                    }
                    for (size_t p = 0; p < f.values.size(); ++p)
                    {
                        out.planes.at(p)[out.kept] = f.values.at(p);
                    }
                    ++out.kept;
                    pixels.at((size_t{ group } * render::cpu::RUN_PIXELS) + lane).push_back(f);
                }
            }
            out.fragments = out.kept;
            out.run_count = out.kept_runs;
            for (std::vector<Fragment> &list : pixels)
            {
                std::ranges::sort(
                    list,
                    [](const Fragment &a, const Fragment &b) {
                        return std::tuple(-a.depth, a.instance, a.primitive) <
                               std::tuple(-b.depth, b.instance, b.primitive);
                    }
                );
            }
        }
    };

    struct Pixel
    {
        Color l{};
        Color t{};
        double dim = 1.0;
        float backdrop_depth = 0.0f;
        float refracting_depth = 0.0f;
    };

    // The backdrop `x` and `y` pixels away from a pixel, whose own takes its place where the content there lies
    // in front of the glass.
    std::pair<Color, Color> seen(const TestBackdrop &backdrop, uint32_t column, uint32_t row, double x, double y)
    {
        const double px = std::clamp(column + x, 0.0, WIDTH - 1.0);
        const double py = std::clamp(row + y, 0.0, TILE_SIZE - 1.0);
        const auto index = [](double at_x, double at_y)
        { return (static_cast<size_t>(at_y) * WIDTH) + static_cast<size_t>(at_x); };
        const size_t here = index(column, row);
        if (backdrop.depth.at(index(std::floor(px + 0.5), std::floor(py + 0.5))) != 0.0f)
        {
            return { backdrop.radiance.at(here), backdrop.transmittance.at(here) };
        }
        std::pair<Color, Color> out;
        for (const double dy : { 0.0, 1.0 })
        {
            for (const double dx : { 0.0, 1.0 })
            {
                const size_t at =
                    index(std::min(std::floor(px) + dx, WIDTH - 1.0), std::min(std::floor(py) + dy, TILE_SIZE - 1.0));
                const double w =
                    std::abs(1.0 - dx - (px - std::floor(px))) * std::abs(1.0 - dy - (py - std::floor(py)));
                for (size_t c = 0; c < 3; ++c)
                {
                    out.first[c] += w * backdrop.radiance.at(at)[c];
                    out.second[c] += w * backdrop.transmittance.at(at)[c];
                }
            }
        }
        return out;
    }

    // What dispersing glass shows, spread from red's offset to blue's.
    std::pair<Color, Color> spread(const TestBackdrop &backdrop, const Fragment &glass, uint32_t column, uint32_t row)
    {
        const double x = glass.at(FragmentPlane::OffsetX);
        const double y = glass.at(FragmentPlane::OffsetY);
        const std::pair<Color, Color> green = seen(backdrop, column, row, x, y);
        const std::array red = { glass.at(FragmentPlane::RedX), glass.at(FragmentPlane::RedY) };
        const std::array blue = { glass.at(FragmentPlane::BlueX), glass.at(FragmentPlane::BlueY) };
        const auto [count, lod, share] = ref::spectrum_sampling(std::hypot(blue[0] - red[0], blue[1] - red[1]));
        std::pair<Color, Color> out;
        for (size_t c = 0; c < 3; ++c)
        {
            out.first[c] = (1.0 - share) * green.first[c];
            out.second[c] = (1.0 - share) * green.second[c];
        }
        for (int i = 0; share > 0.0 && i < static_cast<int>(count); ++i)
        {
            const double t = (4.0 * (i + 0.5) / count) - 2.0;
            const auto [light, through] = seen(
                backdrop, column, row, x + ref::spectrum_offset(red[0], blue[0], t),
                y + ref::spectrum_offset(red[1], blue[1], t)
            );
            const Color color = ref::spectrum_color(i, count);
            for (size_t c = 0; c < 3; ++c)
            {
                out.first[c] += share * (4.0 / count) * color[c] * light[c];
                out.second[c] += share * (4.0 / count) * color[c] * through[c];
            }
        }
        return out;
    }

    bool shows_backdrop(Resolve mode)
    {
        return mode == Resolve::Refract || mode == Resolve::Disperse;
    }

    // The resolve of one pixel in double: `list` sorted, over radiance l and transmittance t.
    Pixel resolved(
        const std::vector<Fragment> &list,
        const Color &l,
        const Color &t,
        float opaque_depth,
        Resolve mode,
        const TestBackdrop &backdrop,
        uint32_t column,
        uint32_t row
    )
    {
        Pixel out{ .backdrop_depth = opaque_depth };
        Color light{};
        Color through = { 1.0, 1.0, 1.0 };
        const Fragment *glass = nullptr;
        const Fragment *nearest = nullptr;
        for (const Fragment &f : list)
        {
            const double a = f.at(FragmentPlane::Alpha);
            const bool transmits = f.mode == BlendMode::Transmission;
            if (transmits && a < 0.0)
            {
                continue;
            }
            const double shift =
                std::max(std::abs(f.at(FragmentPlane::OffsetX)), std::abs(f.at(FragmentPlane::OffsetY)));
            if (mode != Resolve::Layers && transmits && glass == nullptr && a > 0.0 &&
                (shift >= 0.0625 || f.at(FragmentPlane::Blur) >= R_MIN))
            {
                glass = &f;
                if (shows_backdrop(mode))
                {
                    break;
                }
                light = {};
                through = { 1.0, 1.0, 1.0 };
                nearest = nullptr;
                continue;
            }
            nearest = nearest == nullptr ? &f : nearest;
            const Color color = f.color(FragmentPlane::Red);
            const Color weight = f.color(FragmentPlane::WeightR);
            for (size_t c = 0; c < 3; ++c)
            {
                if (f.mode != BlendMode::Multiply)
                {
                    light[c] += through[c] * a * color[c];
                }
                through[c] *= f.mode == BlendMode::Blend      ? 1.0 - a
                              : f.mode == BlendMode::Multiply ? 1.0 + (a * (color[c] - 1.0))
                              : transmits                     ? (1.0 - a) + (a * weight[c])
                                                              : 1.0;
            }
        }
        if (shows_backdrop(mode) && glass != nullptr)
        {
            const double a = glass->at(FragmentPlane::Alpha);
            const size_t here = (size_t{ row } * WIDTH) + column;
            const auto [shown_l, shown_t] =
                mode == Resolve::Disperse
                    ? spread(backdrop, *glass, column, row)
                    : seen(backdrop, column, row, glass->at(FragmentPlane::OffsetX), glass->at(FragmentPlane::OffsetY));
            const Color color = glass->color(FragmentPlane::Red);
            const Color weight = glass->color(FragmentPlane::WeightR);
            out.dim = 0.0;
            for (size_t c = 0; c < 3; ++c)
            {
                const double here_l = backdrop.radiance.at(here)[c];
                const double here_t = backdrop.transmittance.at(here)[c];
                out.l[c] =
                    light[c] + (through[c] * ((a * color[c]) + ((1.0 - a) * here_l) + (a * weight[c] * shown_l[c])));
                out.t[c] = through[c] * (((1.0 - a) * here_t) + (a * weight[c] * shown_t[c]));
                out.dim += through[c] * ((1.0 - a) + (a * weight[c])) / 3.0;
            }
            return out;
        }
        for (size_t c = 0; c < 3; ++c)
        {
            out.l[c] = light[c] + (through[c] * l[c]);
            out.t[c] = through[c] * t[c];
        }
        out.dim = glass != nullptr ? 1.0 : (through[0] + through[1] + through[2]) / 3.0;
        out.backdrop_depth = nearest != nullptr ? nearest->depth : opaque_depth;
        out.refracting_depth = glass != nullptr ? glass->depth : 0.0f;
        return out;
    }

    constexpr float UNTOUCHED = -7.0f;
} // namespace

// Every mode of the resolve against the recurrences in double, at every level, with equal bits
// between levels: ties, interleaved runs, every blend mode, uncovered glass, deep groups, pixels
// without geometry and a band of rows, whose other rows stay as they were.
TEST(cpu_runs, resolve_matches_a_double_reference)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same cases every run
    std::mt19937 random(7);
    const TestBackdrop backdrop(random);
    render::cpu::FrameInputs frame;
    frame.view.width = WIDTH;
    frame.view.height = TILE_SIZE;
    frame.backdrop = &backdrop.view;
    struct Rows
    {
        uint32_t begin = 0;
        uint32_t end = 0;
    };
    size_t refracting_pixels = 0;
    for (const Rows rows : { Rows{ 0, TILE_SIZE }, Rows{ 0, TILE_SIZE }, Rows{ 9, 21 } })
    {
        Case c(random, rows.begin, rows.end);
        std::vector<float> depth(TILE_PIXELS);
        std::vector<uint32_t> instance(TILE_PIXELS);
        std::vector<float> shaded(size_t{ 4 } * TILE_PIXELS);
        for (size_t p = 0; p < TILE_PIXELS; ++p)
        {
            instance[p] = random() % 3U == 0 ? render::cpu::NO_GEOMETRY : 5U;
            depth[p] = 0.01f + (0.0001f * static_cast<float>(p % 50U));
            for (size_t k = 0; k < 4; ++k)
            {
                // The transmittance of ground pixels lies between 0 and 1.
                shaded[(k * TILE_PIXELS) + p] = static_cast<float>(random() % 256U) / 255.0f;
            }
        }
        const render::cpu::TileJob job{ .x = TILE_X, .y = 0, .depth = depth.data(), .instance = instance.data() };
        for (const Resolve mode : { Resolve::Layers, Resolve::Backdrop, Resolve::Refract, Resolve::Disperse })
        {
            std::vector<float> first_level;
            for (const Kernels *level : render::cpu::available_kernels())
            {
                std::vector<float> buffer(PLANES * TILE_PIXELS, UNTOUCHED);
                render::cpu::TilePlanes planes;
                for (size_t p = 0; p < PLANES; ++p)
                {
                    planes.at[p] = buffer.data() + (p * TILE_PIXELS);
                }
                std::ranges::copy(shaded, planes[Plane::Red]);
                for (const Plane plane : { Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage })
                {
                    std::fill_n(planes[plane], TILE_PIXELS, 1.0f);
                }
                const bool any = level->resolve_fragments(frame, job, c.arena.arena, c.arena.lists(), planes, mode);
                bool any_wanted = false;
                for (uint32_t p = 0; p < TILE_PIXELS; ++p)
                {
                    const uint32_t row = p / TILE_SIZE;
                    const uint32_t column = p % TILE_SIZE;
                    const std::string where = std::string(render::cpu::level_name(*level)) + " mode " +
                                              std::to_string(static_cast<int>(mode)) + " pixel " +
                                              std::to_string(column) + ", " + std::to_string(row) + " of " +
                                              std::to_string(c.pixels[p].size()) + " fragments";
                    if (row < rows.begin || row >= rows.end)
                    {
                        if (planes[Plane::TransmittanceG][p] != UNTOUCHED || planes[Plane::OverlayR][p] != 1.0f)
                        {
                            ASSERT_FAIL(where + ": written outside the band");
                        }
                        continue;
                    }
                    if (column >= COLUMNS)
                    {
                        continue;
                    }
                    const bool hit = instance[p] != render::cpu::NO_GEOMETRY;
                    const auto shade = [&](size_t k) { return static_cast<double>(shaded[(k * TILE_PIXELS) + p]); };
                    const Color l = hit ? Color{ shade(0), shade(1), shade(2) } : Color{};
                    const Color t = hit ? Color{ shade(3), shade(3), shade(3) } : Color{ 1.0, 1.0, 1.0 };
                    const Pixel want = resolved(c.pixels[p], l, t, depth[p], mode, backdrop, TILE_X + column, row);
                    const auto close = [&](Plane plane, double value) {
                        return std::abs(static_cast<double>(planes[plane][p]) - value) <=
                               4e-6 * (1.0 + std::abs(value));
                    };
                    if (!close(Plane::Red, want.l[0]) || !close(Plane::Green, want.l[1]) ||
                        !close(Plane::Blue, want.l[2]) || !close(Plane::TransmittanceR, want.t[0]) ||
                        !close(Plane::TransmittanceG, want.t[1]) || !close(Plane::TransmittanceB, want.t[2]))
                    {
                        ASSERT_FAIL(
                            where + ": red " + std::to_string(planes[Plane::Red][p]) + ", want " +
                            std::to_string(want.l[0]) + ", transmittance " +
                            std::to_string(planes[Plane::TransmittanceR][p]) + ", want " + std::to_string(want.t[0])
                        );
                    }
                    for (const Plane plane :
                         { Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage })
                    {
                        if (!close(plane, want.dim))
                        {
                            ASSERT_FAIL(
                                where + ": overlay " + std::to_string(planes[plane][p]) + ", want " +
                                std::to_string(want.dim)
                            );
                        }
                    }
                    if (mode == Resolve::Backdrop)
                    {
                        any_wanted = any_wanted || want.refracting_depth > 0.0f;
                        refracting_pixels += want.refracting_depth > 0.0f ? 1U : 0U;
                        if (planes[Plane::BackdropDepth][p] != want.backdrop_depth ||
                            planes[Plane::RefractingDepth][p] != want.refracting_depth)
                        {
                            ASSERT_FAIL(where + ": depths");
                        }
                    }
                }
                ASSERT_TRUE(mode != Resolve::Backdrop || any == any_wanted);
                ASSERT_TRUE(mode != Resolve::Layers || !any);
                first_level = first_level.empty() ? buffer : first_level;
                ASSERT_TRUE(std::ranges::equal(
                    buffer, first_level, {}, [](float v) { return std::bit_cast<uint32_t>(v); },
                    [](float v) { return std::bit_cast<uint32_t>(v); }
                ));
            }
        }
    }
    ASSERT_TRUE(refracting_pixels > 100);
}

// Additive layers in front of each other sum past the largest half, which the stored radiance keeps
// to. The run's other pixels keep their sums.
TEST(cpu_runs, resolve_keeps_to_the_half_range)
{
    TestArena arena(TILE_PIXELS, render::cpu::TILE_GROUPS, render::cpu::FRAGMENT_PLANES, 0.0f);
    render::cpu::FragmentArena &out = arena.arena;
    out.row_begin = 0;
    out.row_end = TILE_SIZE;
    constexpr uint32_t layers = 4;
    constexpr uint32_t bright = 3; // the pixel
    for (uint32_t layer = 0; layer < layers; ++layer)
    {
        out.runs[layer] = { .instance = 1,
                            .primitive =
                                layer | (static_cast<uint32_t>(BlendMode::Additive) << render::cpu::BLEND_MODE_SHIFT),
                            .first = layer * render::cpu::RUN_PIXELS,
                            .group = 0,
                            .mask = 0xFF };
        for (uint32_t lane = 0; lane < render::cpu::RUN_PIXELS; ++lane)
        {
            const size_t at = (size_t{ layer } * render::cpu::RUN_PIXELS) + lane;
            out[FragmentPlane::Depth][at] = 0.1f * static_cast<float>(layer + 1);
            out[FragmentPlane::Alpha][at] = 1.0f;
            for (const FragmentPlane plane : { FragmentPlane::Red, FragmentPlane::Green, FragmentPlane::Blue })
            {
                out[plane][at] = lane == bright ? 30000.0f : 100.0f;
            }
        }
    }
    out.kept_runs = out.run_count = layers;
    out.kept = out.fragments = layers * render::cpu::RUN_PIXELS;
    render::cpu::FrameInputs frame;
    frame.view.width = TILE_SIZE;
    frame.view.height = TILE_SIZE;
    std::vector<uint32_t> instance(TILE_PIXELS, render::cpu::NO_GEOMETRY);
    std::vector<float> opaque(TILE_PIXELS, 0.0f);
    const render::cpu::TileJob job{ .x = 0, .y = 0, .depth = opaque.data(), .instance = instance.data() };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        std::vector<float> buffer(PLANES * TILE_PIXELS, 0.0f);
        render::cpu::TilePlanes planes;
        for (size_t p = 0; p < PLANES; ++p)
        {
            planes.at[p] = buffer.data() + (p * TILE_PIXELS);
        }
        level->resolve_fragments(frame, job, out, arena.lists(), planes, Resolve::Layers);
        for (const Plane plane : { Plane::Red, Plane::Green, Plane::Blue })
        {
            ASSERT_EQ(planes[plane][bright], render::cpu::MAX_HALF);
            ASSERT_EQ(planes[plane][bright + 1], 400.0f);
        }
    }
}
