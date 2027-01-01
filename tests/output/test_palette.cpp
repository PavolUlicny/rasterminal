#include "src/output/palette/candidates.h"
#include "src/output/palette/fit.h"
#include "src/output/palette/map.h"
#include "src/output/palette/nearest.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"
#include "src/output/palette/sample.h"
#include "src/output/palette/tracker.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/simd/levels.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using palette::Area;
    using palette::Candidates;
    using palette::Mapper;
    using palette::Mix;
    using palette::Palette;

    constexpr uint32_t BACKGROUND = 0x201810; // 16, 24, 32

    Color as_code(Lab lab)
    {
        return srgb8_from_cielab(lab);
    }

    std::mt19937_64 repeatable()
    {
        return std::mt19937_64(11); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    }

    void set(TestImage &image, uint32_t x, uint32_t y, uint32_t pixel)
    {
        image.set(
            x, y, static_cast<uint8_t>(palette::red(pixel)), static_cast<uint8_t>(palette::green(pixel)),
            static_cast<uint8_t>(palette::blue(pixel)), static_cast<uint8_t>(x * 31)
        );
    }

    // Background around three parts: a slow ramp, noise and runs of one color.
    TestImage mixed_picture(uint32_t width, uint32_t height)
    {
        TestImage image(width, height, 5);
        std::mt19937_64 random = repeatable();
        uint32_t run = 0;
        for (uint32_t y = 0; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                const uint32_t part = (4 * x) / width;
                uint32_t pixel = BACKGROUND;
                if (y >= 2 && x >= 3 && part == 0)
                {
                    // Greens up to 3 apart, which is just smooth or just not.
                    const uint32_t rough = y % 12 < 6 ? 0 : static_cast<uint32_t>(random() % 4);
                    pixel = (60 + (y / 3)) | ((90 + (y / 4) + rough) << 8u) | ((120 + (x / 5)) << 16u);
                }
                else if (y >= 2 && part == 1)
                {
                    pixel = static_cast<uint32_t>(random()) & 0xFFFFFFu;
                }
                else if (y >= 2 && part == 2)
                {
                    run = random() % 5 == 0 ? static_cast<uint32_t>(random()) & 0xFFFFFFu : run;
                    pixel = run;
                }
                set(image, x, y, pixel);
            }
        }
        return image;
    }

    Palette palette_for(const TestImage &image, std::optional<uint32_t> background, size_t count)
    {
        palette::Tracker tracker(as_code);
        return tracker.still(image.view(), background, count, nullptr);
    }

    // What the mapping has to give, pixel by pixel and without a vector.
    class PlainMap
    {
      public:
        PlainMap(const TestImage &image, Area area, const palette::detail::MapJob &job, Candidates &candidates)
            : m_image(image), m_area(area), m_job(job), m_candidates(candidates),
              m_first(size_t{ area.width } * area.height), m_second(m_first)
        {
            uint32_t begin = area.width;
            uint32_t end = 0;
            for (uint32_t y = 0; y < area.height; y++)
            {
                for (uint32_t x = 0; x < area.width; x++)
                {
                    if (pixel(x, y) != candidates.palette().background)
                    {
                        begin = std::min(begin, x);
                        end = std::max(end, x + 1);
                    }
                }
            }
            for (uint32_t y = 0; y < area.height; y++)
            {
                for (uint32_t x = 0; x < area.width; x++)
                {
                    map(x, y, x >= begin + 2 && x + 2 < end && smooth(x, y));
                }
            }
        }

        [[nodiscard]] const std::vector<uint8_t> &first() const { return m_first; }
        [[nodiscard]] const std::vector<uint8_t> &second() const { return m_second; }

      private:
        [[nodiscard]] uint32_t pixel(uint32_t x, uint32_t y) const
        {
            return palette::pixel_at(m_image.at(m_area.x, m_area.y + y), x);
        }

        [[nodiscard]] bool smooth(uint32_t x, uint32_t y) const
        {
            const auto code = [&](int dx, int dy)
            {
                const int row =
                    std::clamp(static_cast<int>(m_area.y + y) + dy, 0, static_cast<int>(m_image.height) - 1);
                return int{ m_image.at(
                    static_cast<uint32_t>(static_cast<int>(m_area.x + x) + dx), static_cast<uint32_t>(row)
                )[1] };
            };
            const std::array<int, 5> codes = { code(0, 0), code(-2, 0), code(2, 0), code(0, -2), code(0, 2) };
            return *std::ranges::max_element(codes) - *std::ranges::min_element(codes) <= 2;
        }

        void map(uint32_t x, uint32_t y, bool is_smooth)
        {
            const size_t at = (size_t{ y } * m_area.width) + x;
            const uint32_t p = pixel(x, y);
            if (p == m_candidates.palette().background)
            {
                m_first[at] = m_second[at] = 0;
                return;
            }
            if (is_smooth)
            {
                const palette::Pair pair = m_candidates.pair_for(p, m_spare);
                const auto turn = [&](int limit) { return pair.share > limit ? pair.second : pair.first; };
                const uint32_t row = m_area.y + y;
                if (m_job.noise != nullptr)
                {
                    m_first[at] = m_second[at] = turn(m_job.noise[((row % 64) * 64) + ((m_area.x + x) % 64)]);
                    return;
                }
                m_first[at] = turn(m_job.second == nullptr && row % 2 != 0 ? 191 : 64);
                m_second[at] = turn(191);
                return;
            }
            const Candidates::Lookup cells(m_candidates);
            const Candidates::Cell &cell = cells.at(p, m_spare);
            const int r = Candidates::half_codes(palette::red(p));
            const int g = Candidates::half_codes(palette::green(p));
            const int b = Candidates::half_codes(palette::blue(p));
            const int above = y == 0 ? -1 : m_first[at - m_area.width];
            std::array<int, Candidates::COUNT> cost{};
            for (size_t k = 0; k < cost.size(); k++)
            {
                cost[k] = cell.base[k] + (cell.red[k] * r) + (cell.green[k] * g) + (cell.blue[k] * b);
                cost[k] = std::clamp(cost[k] - (cell.color[k] == above ? m_job.run_price : 0), -6000, 8000);
            }
            const auto best = static_cast<size_t>(std::ranges::min_element(cost) - cost.begin());
            uint8_t color = cell.color[best];
            for (size_t k = 0; k < cost.size(); k++)
            {
                if (x > 0 && cell.color[k] == m_first[at - 1] && cost[k] <= cost[best] + m_job.run_price)
                {
                    color = cell.color[k];
                }
            }
            m_first[at] = m_second[at] = color;
        }

        const TestImage &m_image;
        Area m_area;
        const palette::detail::MapJob &m_job;
        Candidates &m_candidates;
        Candidates::Cell m_spare;
        std::vector<uint8_t> m_first;
        std::vector<uint8_t> m_second;
    };
} // namespace

TEST(palette_pixel, finds_the_ends_of_what_is_not_background)
{
    std::mt19937_64 random = repeatable();
    const palette::OtherPixels others(BACKGROUND);
    for (uint32_t width = 1; width < 70; width++)
    {
        TestImage row(width, 1);
        for (int round = 0; round < 8; round++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                set(row, x, 0, BACKGROUND);
            }
            // One bit of one channel is enough.
            size_t first = width;
            size_t last = 0;
            for (int i = 0; i < round % 3; i++)
            {
                const auto x = static_cast<uint32_t>(random() % width);
                set(row, x, 0, BACKGROUND ^ (1u << (random() % 24)));
                first = std::min<size_t>(first, x);
                last = std::max<size_t>(last, x + 1);
            }
            ASSERT_EQ(others.first(row.bytes.data(), 0, width), first);
            ASSERT_EQ(others.last(row.bytes.data(), 0, width), last);
        }
    }
}

TEST(palette_map, every_level_gives_what_the_plain_code_gives)
{
    const TestImage image = mixed_picture(331, 40);
    std::vector<uint8_t> noise(size_t{ 64 } * 64);
    std::mt19937_64 random = repeatable();
    for (uint8_t &value : noise)
    {
        value = static_cast<uint8_t>(random());
    }
    // Areas in the middle of the picture, down to one column.
    const std::array<Area, 6> areas = { { { .x = 0, .y = 0, .width = 331, .height = 40 },
                                          { .x = 0, .y = 34, .width = 331, .height = 6 },
                                          { .x = 9, .y = 7, .width = 200, .height = 12 },
                                          { .x = 90, .y = 1, .width = 17, .height = 5 },
                                          { .x = 100, .y = 13, .width = 1, .height = 6 },
                                          { .x = 300, .y = 6, .width = 31, .height = 6 } } };
    for (const size_t count : { size_t{ 2 }, size_t{ 16 }, size_t{ 128 }, size_t{ 250 } })
    {
        for (const std::optional<uint32_t> background : { std::optional(BACKGROUND), std::optional<uint32_t>() })
        {
            Candidates candidates;
            candidates.use(palette_for(image, background, count));
            for (const Area area : areas)
            {
                for (const int style : { 0, 1, 2, 3 })
                {
                    const size_t size = size_t{ area.width } * area.height;
                    // Exactly sized, so that the address sanitizer sees a write past the end.
                    std::vector<uint8_t> first(size, 254);
                    std::vector<uint8_t> second(size, 254);
                    const palette::detail::MapJob job{ .picture = image.view(),
                                                       .area = area,
                                                       .noise = style == 1 ? noise.data() : nullptr,
                                                       .run_price = static_cast<int16_t>(style == 3 ? 160 : 24),
                                                       .to = first.data(),
                                                       .second = style == 2 ? second.data() : nullptr };
                    const PlainMap want(image, area, job, candidates);
                    for (const int64_t level : simd::levels())
                    {
                        std::ranges::fill(first, uint8_t{ 254 });
                        Mapper::Scratch scratch;
                        scratch.pairs.resize(palette::detail::KNOWN_PAIRS);
                        simd::at(level, palette::detail::dispatched_map)(job, candidates, scratch);
                        if (first != want.first() || (style == 2 && second != want.second()))
                        {
                            ASSERT_FAIL(std::string(simd::name(level)) + " differs in style " + std::to_string(style));
                        }
                    }
                }
            }
        }
    }
}

TEST(palette_map, colors_are_the_nearest_ones_but_for_the_price_of_a_run)
{
    const TestImage image = mixed_picture(200, 60);
    for (const size_t count : { size_t{ 16 }, size_t{ 64 }, size_t{ 128 }, size_t{ 250 } })
    {
        const Palette colors = palette_for(image, BACKGROUND, count);
        Mapper mapper(1);
        mapper.use(colors);
        for (const float price : { 0.0f, 1.5f })
        {
            std::vector<uint8_t> numbers(size_t{ image.width } * image.height);
            mapper.map(
                image.view(), { .width = image.width, .height = image.height }, { .run_price = price }, numbers.data(),
                nullptr, 0
            );
            double lost = 0;
            size_t textured = 0;
            for (size_t i = 0; i < numbers.size(); i++)
            {
                const auto x = static_cast<uint32_t>(i % image.width);
                const uint32_t pixel = palette::pixel_at(image.at(0, static_cast<uint32_t>(i / image.width)), x);
                ASSERT_EQ(numbers[i] == 0, pixel == BACKGROUND);
                if (pixel == BACKGROUND || x < image.width / 4) // the ramp mixes colors on purpose
                {
                    continue;
                }
                const Lab lab = palette::lab_of_pixel(pixel);
                float nearest = 1e9f;
                for (size_t c = 1; c < colors.colors.size(); c++)
                {
                    nearest = std::min(nearest, palette::squared_distance(colors.lab[c], lab));
                }
                lost += static_cast<double>(palette::squared_distance(colors.lab[numbers[i]], lab) - nearest);
                textured++;
            }
            // Squared dE. The costs are linear within a cell, which is not quite exact.
            ASSERT_TRUE(lost / static_cast<double>(textured) < 0.25 + (2.0 * static_cast<double>(price)));
        }
    }
}

// Shares of a pair show the color between them, whichever way they take turns.
TEST(palette_map, smooth_areas_average_to_their_color)
{
    TestImage image(256, 128);
    for (uint32_t y = 0; y < image.height; y++)
    {
        for (uint32_t x = 0; x < image.width; x++)
        {
            const uint32_t light = 100 + (y / 6);
            set(image, x, y, light | (light << 8u) | (light << 16u));
        }
    }
    // Every other shade, so that half of them need two colors.
    Palette colors;
    for (uint32_t light = 99; light < 125; light += 2)
    {
        const auto code = static_cast<uint8_t>(light);
        const Lab lab = cielab_from_srgb8({ code, code, code });
        colors.lab.L[colors.colors.size()] = lab.L;
        colors.colors.emplace_back(code, code, code);
    }
    Mapper mapper(1);
    mapper.use(colors);
    for (const Mix mix : { Mix::Rows, Mix::Noise })
    {
        std::vector<uint8_t> numbers(size_t{ image.width } * image.height);
        mapper.map(
            image.view(), { .width = image.width, .height = image.height }, { .mix = mix }, numbers.data(), nullptr, 0
        );
        double error = 0;
        for (uint32_t y = 4; y + 8 < image.height; y += 6)
        {
            double sum = 0;
            for (uint32_t row = y; row < y + 2; row++)
            {
                for (uint32_t x = 8; x < 248; x++)
                {
                    sum += static_cast<double>(colors.lab.L[numbers[(size_t{ row } * image.width) + x]]);
                }
            }
            const auto want = static_cast<double>(palette::lab_of_pixel(palette::pixel_at(image.at(0, y), 8)).L);
            error += std::fabs((sum / 480) - want);
        }
        // Without pairs half of the shades would be 0.4 off. A few still are: next to the edge of a
        // cell one of their two colors is not among its four.
        ASSERT_TRUE(error / 20 < 0.06);
    }
}

TEST(palette_candidates, threads_that_fill_the_same_cells_agree)
{
    const TestImage image = mixed_picture(480, 96);
    Mapper alone(1);
    Mapper together(8);
    platform::ThreadPool pool(8);
    for (const size_t count : { size_t{ 64 }, size_t{ 200 }, size_t{ 96 } })
    {
        const Palette colors = palette_for(image, BACKGROUND, count);
        alone.use(colors);
        together.use(colors);
        std::vector<uint8_t> want(size_t{ image.width } * image.height);
        std::vector<uint8_t> got(want.size());
        for (uint32_t y = 0; y < image.height; y += 6)
        {
            alone.map(
                image.view(), { .y = y, .width = image.width, .height = 6 }, {},
                want.data() + (size_t{ y } * image.width), nullptr, 0
            );
        }
        pool.parallel_for(
            image.height / 6, 1,
            [&](size_t begin, size_t end, size_t slot)
            {
                for (size_t band = begin; band < end; band++)
                {
                    const auto y = static_cast<uint32_t>(6 * band);
                    together.map(
                        image.view(), { .y = y, .width = image.width, .height = 6 }, {},
                        got.data() + (size_t{ y } * image.width), nullptr, slot
                    );
                }
            }
        );
        ASSERT_TRUE(got == want);
    }
}

namespace
{
    // Colors so close together that many of them come into question for a pixel.
    Palette crowd(size_t count, uint32_t range, std::mt19937_64 &random)
    {
        Palette colors;
        const auto code = [&random](uint32_t least, uint32_t codes)
        { return static_cast<uint8_t>(least + (static_cast<uint32_t>(random()) % codes)); };
        const std::array<uint8_t, 3> least = { code(0, 200), code(0, 200), code(0, 200) };
        for (size_t i = 0; i < count; i++)
        {
            const Color color = { code(least[0], range), code(least[1], range), code(least[2], range) };
            const Lab lab = cielab_from_srgb8(color);
            colors.lab.L[i] = lab.L;
            colors.lab.a[i] = lab.a;
            colors.lab.b[i] = lab.b;
            colors.colors.push_back(color);
        }
        return colors;
    }

    uint32_t pixel_near(const Palette &colors, std::mt19937_64 &random)
    {
        const Color color = colors.colors[static_cast<uint32_t>(random()) % colors.colors.size()];
        const auto moved = [&random](uint8_t code)
        { return static_cast<uint32_t>(std::clamp(int{ code } + static_cast<int>(random() % 41) - 20, 0, 255)); };
        return moved(color.r) | (moved(color.g) << 8u) | (moved(color.b) << 16u);
    }

    // What a pair costs in dE, with the limits and the noise of Candidates. Both colors are the same when
    // one is enough.
    float cost_of(size_t first, size_t second, Lab color, const Palette &colors)
    {
        const Lab start = colors.lab[first];
        const Lab way = { colors.lab[second].L - start.L, colors.lab[second].a - start.a,
                          colors.lab[second].b - start.b };
        const float length = palette::squared_distance(colors.lab[second], start);
        const float alone = std::sqrt(palette::squared_distance(start, color));
        if (length == 0.0f)
        {
            return alone;
        }
        const float share =
            (((color.L - start.L) * way.L) + ((color.a - start.a) * way.a) + ((color.b - start.b) * way.b)) / length;
        if (length > 2.5f * 2.5f || std::fabs(way.L) > 1.2f || share <= 0.0f || share >= 1.0f)
        {
            return 1e9f;
        }
        const Lab mixed = { start.L + (share * way.L), start.a + (share * way.a), start.b + (share * way.b) };
        return std::sqrt(palette::squared_distance(mixed, color)) + (0.08f * std::sqrt(length));
    }

    // The distance to the best mix of two of the four nearest colors or to the nearest one alone, with
    // what the noise of a mix costs. Looks at every color.
    float least_cost(uint32_t pixel, const Palette &colors)
    {
        const Lab color = palette::lab_of_pixel(pixel);
        std::vector<std::pair<float, size_t>> near;
        near.reserve(colors.colors.size());
        for (size_t i = 0; i < colors.colors.size(); i++)
        {
            near.emplace_back(std::sqrt(palette::squared_distance(colors.lab[i], color)), i);
        }
        std::ranges::partial_sort(near, near.begin() + Candidates::COUNT);
        float least = near[0].first;
        for (size_t i = 0; i < Candidates::COUNT; i++)
        {
            for (size_t j = i + 1; j < Candidates::COUNT && near[j].first < near[0].first + 2.5f; j++)
            {
                least = std::min(least, cost_of(near[i].second, near[j].second, color, colors));
            }
        }
        return least;
    }
} // namespace

// The lists of close colors leave out none that matters.
TEST(palette_candidates, a_crowded_palette_finds_the_same_pairs_as_a_look_at_every_color)
{
    std::mt19937_64 random = repeatable();
    for (const size_t count : { size_t{ 129 }, size_t{ 192 }, size_t{ 250 } })
    {
        size_t mixed = 0;
        for (const uint32_t range : { 16u, 24u, 32u, 40u, 48u, 56u })
        {
            const Palette colors = crowd(count, range, random);
            Candidates candidates;
            candidates.use(colors);
            Candidates::Cell spare;
            for (int i = 0; i < 2000; i++)
            {
                const uint32_t pixel = pixel_near(colors, random);
                const palette::Pair pair = candidates.pair_for(pixel, spare);
                const float cost = cost_of(pair.first, pair.second, palette::lab_of_pixel(pixel), colors);
                ASSERT_NEAR(cost, least_cost(pixel, colors), 1e-3);
                mixed += static_cast<size_t>(pair.first != pair.second);
            }
        }
        ASSERT_TRUE(mixed > 300);
    }
}

// Every color up to 2.5 dE further away than the nearest one, for each pixel of a cell.
TEST(palette_candidates, the_close_colors_of_a_cell_hold_all_that_its_pixels_need)
{
    std::mt19937_64 random = repeatable();
    for (int round = 0; round < 24; round++)
    {
        Palette colors = crowd(round % 3 == 0 ? 130 : 250, 24 + (8 * (static_cast<uint32_t>(round) % 5)), random);
        if (round % 2 == 0)
        {
            colors.background = BACKGROUND;
        }
        Candidates candidates;
        candidates.use(colors);
        const Candidates::Lookup cells(candidates);
        Candidates::Cell spare;
        for (int i = 0; i < 60; i++)
        {
            const uint32_t corner = pixel_near(colors, random) & 0xF8F8F8u;
            const Candidates::Cell &cell = cells.at(corner, spare);
            for (uint32_t code = 0; code < 512; code++)
            {
                const uint32_t pixel = corner | (code & 7u) | ((code & 56u) << 5u) | ((code & 448u) << 10u);
                const Lab lab = palette::lab_of_pixel(pixel);
                std::array<float, palette::MAX_COLORS> distance{};
                float nearest = 1e9f;
                for (size_t j = colors.first(); j < colors.colors.size(); j++)
                {
                    distance[j] = std::sqrt(palette::squared_distance(colors.lab[j], lab));
                    nearest = std::min(nearest, distance[j]);
                }
                for (size_t j = colors.first(); j < colors.colors.size(); j++)
                {
                    const bool close = ((cell.close[j / 64] >> (j % 64)) & 1u) != 0;
                    ASSERT_TRUE(close || distance[j] >= nearest + 2.5f);
                }
            }
        }
    }
}

namespace
{
    double distance_to_nearest(const palette::Cells &cells, const std::vector<Lab> &points)
    {
        double sum = 0;
        double weight = 0;
        for (size_t i = 0; i < cells.size(); i++)
        {
            float nearest = 1e9f;
            for (const Lab point : points)
            {
                nearest = std::min(nearest, palette::squared_distance(point, cells[i]));
            }
            sum += static_cast<double>(nearest * cells.weight[i]);
            weight += static_cast<double>(cells.weight[i]);
        }
        return sum / weight;
    }

    // Clouds of colors, each around its own middle.
    palette::Cells clouds(size_t count, float moved)
    {
        palette::Cells cells;
        std::mt19937_64 random = repeatable();
        const auto part = [&random](float range)
        { return (static_cast<float>(random() % 10001) / 10000.0f * 2.0f * range) - range; };
        for (size_t cloud = 0; cloud < count; cloud++)
        {
            const Lab middle = { 50.0f + part(40), part(50), part(50) };
            for (int i = 0; i < 40; i++)
            {
                cells.add({ middle.L + moved + part(1), middle.a + part(1), middle.b + part(1) }, 1.0f + part(0.5f));
            }
        }
        return cells;
    }
} // namespace

TEST(palette_fit, every_level_finds_the_same_nearest_points)
{
    const palette::Cells cells = clouds(3, 0);
    for (const size_t count : { size_t{ 1 }, size_t{ 2 }, size_t{ 37 }, size_t{ 120 } })
    {
        // Some of the cells, the last one twice, so that there are ties.
        palette::Cells points;
        for (size_t j = 0; j < count; j++)
        {
            points.add(cells[std::min(j, count - 2) % cells.size()], 1);
        }
        for (const size_t size : { size_t{ 1 }, size_t{ 7 }, size_t{ 16 }, size_t{ 119 } })
        {
            std::vector<float> first_distance;
            std::vector<float> first_second;
            for (const int64_t level : simd::levels())
            {
                // Exactly sized, so that the address sanitizer sees a write past the end.
                std::vector<int32_t> point(size);
                std::vector<float> distance(size);
                std::vector<float> second(size);
                simd::at(level, palette::detail::dispatched_nearest)({ .L = cells.L.data(),
                                                                       .a = cells.a.data(),
                                                                       .b = cells.b.data(),
                                                                       .cells = size,
                                                                       .point_L = points.L.data(),
                                                                       .point_a = points.a.data(),
                                                                       .point_b = points.b.data(),
                                                                       .points = count,
                                                                       .point = point.data(),
                                                                       .distance = distance.data(),
                                                                       .second = second.data() });
                if (first_distance.empty())
                {
                    first_distance = distance;
                    first_second = second;
                }
                ASSERT_TRUE(distance == first_distance && second == first_second);
                for (size_t i = 0; i < size; i++)
                {
                    std::vector<float> all(count);
                    for (size_t j = 0; j < count; j++)
                    {
                        all[j] = palette::squared_distance(points[j], cells[i]);
                    }
                    ASSERT_EQ(static_cast<std::ptrdiff_t>(point[i]), std::ranges::min_element(all) - all.begin());
                    std::ranges::sort(all);
                    const auto near = [](float got, float want) { return std::fabs(got - want) <= 1e-6f * want; };
                    ASSERT_TRUE(near(distance[i], all[0]));
                    ASSERT_TRUE(count == 1 ? second[i] > 1e30f : near(second[i], all[1]));
                }
            }
        }
    }
}

namespace
{
    // Sums of colors with weights, for a range of cells.
    struct Sums
    {
        double weight = 0;
        std::array<double, 3> color{};
        double squares = 0;

        void add(Lab lab, double amount)
        {
            weight += amount;
            const std::array<float, 3> axes = { lab.L, lab.a, lab.b };
            for (size_t axis = 0; axis < axes.size(); axis++)
            {
                const auto value = static_cast<double>(axes[axis]);
                color[axis] += amount * value;
                squares += amount * value * value;
            }
        }
        [[nodiscard]] double variance() const
        {
            return squares - (((color[0] * color[0]) + (color[1] * color[1]) + (color[2] * color[2])) / weight);
        }
    };

    Sums sums_of(const palette::Cells &cells, std::span<const size_t> members)
    {
        Sums sums;
        for (const size_t i : members)
        {
            sums.add(cells[i], static_cast<double>(cells.weight[i]));
        }
        return sums;
    }

    // Cuts the group with the most variance where the least is left, sorting it again each time.
    std::vector<Sums> plain_cuts(const palette::Cells &cells, size_t count)
    {
        std::vector<std::vector<size_t>> groups(1, std::vector<size_t>(cells.size()));
        std::iota(groups[0].begin(), groups[0].end(), size_t{ 0 });
        while (groups.size() < count)
        {
            std::vector<size_t> &worst = *std::ranges::max_element(
                groups, {}, [&](const std::vector<size_t> &group) { return sums_of(cells, group).variance(); }
            );
            double least = 1e300;
            std::vector<size_t> left;
            std::vector<size_t> right;
            for (const std::vector<float> *axis : { &cells.L, &cells.a, &cells.b })
            {
                std::vector<size_t> order = worst;
                std::ranges::sort(order, {}, [axis](size_t i) { return std::pair((*axis)[i], i); });
                for (size_t cut = 1; cut < order.size(); cut++)
                {
                    const std::span<const size_t> all(order);
                    const double rest =
                        sums_of(cells, all.first(cut)).variance() + sums_of(cells, all.subspan(cut)).variance();
                    if (rest < least - 1e-6)
                    {
                        least = rest;
                        left.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(cut));
                        right.assign(all.begin() + static_cast<std::ptrdiff_t>(cut), all.end());
                    }
                }
            }
            worst = left;
            groups.push_back(right);
        }
        std::vector<Sums> sums(groups.size());
        std::ranges::transform(
            groups, sums.begin(), [&](const std::vector<size_t> &group) { return sums_of(cells, group); }
        );
        return sums;
    }
} // namespace

TEST(palette_fit, cuts_like_plain_code)
{
    std::mt19937_64 random = repeatable();
    for (int round = 0; round < 12; round++)
    {
        // Whole numbers, so that sums are exact in any order.
        const auto value = [&random](int least)
        { return static_cast<float>(least + static_cast<int>(random() % 101)); };
        palette::Cells cells;
        for (int i = 0; i < 150; i++)
        {
            cells.add({ value(0), value(-50), value(-50) }, 1.0f + static_cast<float>(random() % 9));
        }
        const std::vector<Sums> want = plain_cuts(cells, 12);
        const std::vector<Lab> points = palette::fit(cells, want.size(), 0, nullptr);
        ASSERT_EQ(points.size(), want.size());
        for (size_t j = 0; j < want.size(); j++)
        {
            ASSERT_NEAR(points[j].L, want[j].color[0] / want[j].weight, 1e-3);
            ASSERT_NEAR(points[j].a, want[j].color[1] / want[j].weight, 1e-3);
            ASSERT_NEAR(points[j].b, want[j].color[2] / want[j].weight, 1e-3);
        }
    }
}

TEST(palette_fit, finds_every_cloud)
{
    platform::ThreadPool pool(4);
    for (const size_t count : { size_t{ 1 }, size_t{ 2 }, size_t{ 20 }, size_t{ 200 } })
    {
        const palette::Cells cells = clouds(count, 0);
        const std::vector<Lab> points = palette::fit(cells, count, 5, nullptr);
        ASSERT_TRUE(points.size() <= count);
        // A cloud's own spread is 1 squared dE.
        ASSERT_TRUE(distance_to_nearest(cells, points) < (count == 200 ? 4.0 : 1.5));
        const std::vector<Lab> threads = palette::fit(cells, count, 5, &pool);
        ASSERT_EQ(threads.size(), points.size());
        for (size_t i = 0; i < points.size(); i++)
        {
            ASSERT_TRUE(palette::squared_distance(threads[i], points[i]) == 0.0f);
        }
    }
    // No more points than there are colors.
    palette::Cells two;
    two.add({ 10, 0, 0 }, 3);
    two.add({ 90, 0, 0 }, 1);
    ASSERT_TRUE(palette::fit(two, 64, 5, nullptr).size() <= 2);
    ASSERT_TRUE(distance_to_nearest(two, palette::fit(two, 64, 5, nullptr)) < 1e-4);
}

TEST(palette_fit, a_follower_moves_only_what_it_has_to)
{
    palette::Follower follower;
    const palette::Cells before = clouds(24, 0);
    follower.step(before, 24, 5, nullptr);
    for (int i = 0; i < 6; i++)
    {
        follower.step(before, 24, 5, nullptr);
    }
    const std::vector<Lab> settled = follower.points();
    const auto moved = [&]
    {
        size_t count = 0;
        for (size_t i = 0; i < settled.size(); i++)
        {
            count += static_cast<size_t>(palette::squared_distance(settled[i], follower.points()[i]) > 0);
        }
        return count;
    };
    follower.step(before, 24, 5, nullptr);
    ASSERT_EQ(moved(), 0u);
    follower.step(clouds(24, 0.3f), 24, 5, nullptr);
    ASSERT_TRUE(moved() <= 4);
    follower.step(clouds(24, 6), 24, 5, nullptr);
    follower.step(clouds(24, 6), 24, 5, nullptr);
    ASSERT_TRUE(distance_to_nearest(clouds(24, 6), follower.points()) < 3.0);
    // Another number of colors is met within a few steps.
    for (const size_t count : { size_t{ 60 }, size_t{ 9 } })
    {
        for (int i = 0; i < 4; i++)
        {
            follower.step(before, count, 5, nullptr);
            ASSERT_TRUE(follower.points().size() <= std::max<size_t>(count, 60));
        }
        ASSERT_TRUE(follower.points().size() <= count && follower.points().size() > count / 2);
    }
}

namespace
{
    // Shades of one hue in front of the background.
    TestImage shades(uint32_t red, uint32_t blue)
    {
        TestImage image(300, 200);
        for (uint32_t y = 0; y < image.height; y++)
        {
            for (uint32_t x = 0; x < image.width; x++)
            {
                const uint32_t light = 20 + ((x * y) % 200);
                const bool front = y > 0 && x > 50;
                set(image, x, y,
                    front ? ((light * red) / 255) | ((light / 2) << 8u) | (((light * blue) / 255) << 16u) : BACKGROUND);
            }
        }
        return image;
    }

    float error_of(const Palette &colors, const TestImage &image)
    {
        palette::Sample sample;
        sample.read(image.view(), colors.background, nullptr);
        return sample.error(image.view(), colors, nullptr).value_or(1e9f);
    }
} // namespace

TEST(palette_sample, groups_every_pixel_but_the_background_on_any_number_of_threads)
{
    struct Group
    {
        float count = 0;
        std::array<float, 3> sum{};
    };
    platform::ThreadPool pool(4);
    const TestImage image = mixed_picture(150, 60);
    const auto pixel = [&image](uint32_t x, uint32_t y) { return palette::pixel_at(image.at(0, y), x); };
    const auto is_smooth = [&](uint32_t x, uint32_t y)
    {
        if (x < 2 || y < 2 || x + 2 >= image.width || y + 2 >= image.height)
        {
            return false;
        }
        const std::array<uint32_t, 5> codes = { palette::green(pixel(x, y)), palette::green(pixel(x - 2, y)),
                                                palette::green(pixel(x + 2, y)), palette::green(pixel(x, y - 2)),
                                                palette::green(pixel(x, y + 2)) };
        return *std::ranges::max_element(codes) - *std::ranges::min_element(codes) <= 2;
    };
    palette::Sample alone;
    palette::Sample together;
    // A larger picture first, whose pixels must not stay.
    const TestImage larger = mixed_picture(170, 90);
    alone.read(larger.view(), std::nullopt, nullptr);
    together.read(larger.view(), std::nullopt, &pool);
    for (const std::optional<uint32_t> background : { std::optional(BACKGROUND), std::optional<uint32_t>() })
    {
        // Groups are 2 codes wide in smooth areas, where pixels count twice, and 4 elsewhere. Those of
        // textures come first, each kind in the order of its first pixels.
        std::array<std::vector<Group>, 2> groups;
        std::array<std::map<uint32_t, size_t>, 2> places;
        for (uint32_t y = 0; y < image.height; y++)
        {
            for (uint32_t x = 0; x < image.width; x++)
            {
                const uint32_t code = pixel(x, y);
                if (code == background)
                {
                    continue;
                }
                const size_t kind = is_smooth(x, y) ? 1 : 0;
                const uint32_t key = code & (kind == 1 ? 0xFEFEFEu : 0xFCFCFCu);
                const auto [place, added] = places[kind].try_emplace(key, groups[kind].size());
                if (added)
                {
                    groups[kind].emplace_back();
                }
                Group &group = groups[kind][place->second];
                group.count++;
                group.sum[0] += static_cast<float>(palette::red(code));
                group.sum[1] += static_cast<float>(palette::green(code));
                group.sum[2] += static_cast<float>(palette::blue(code));
            }
        }
        alone.read(image.view(), background, nullptr);
        together.read(image.view(), background, &pool);
        const palette::Cells &cells = alone.cells();
        ASSERT_TRUE(cells.L == together.cells().L && cells.a == together.cells().a);
        ASSERT_TRUE(cells.b == together.cells().b && cells.weight == together.cells().weight);
        ASSERT_EQ(cells.size(), groups[0].size() + groups[1].size());
        for (size_t i = 0; i < cells.size(); i++)
        {
            const bool smooth = i >= groups[0].size();
            const Group &group = smooth ? groups[1][i - groups[0].size()] : groups[0][i];
            const auto light = [&group](size_t channel)
            { return palette::linear_light_at(group.sum[channel] / group.count).value; };
            ASSERT_TRUE(palette::squared_distance(cells[i], cielab_from_linear(light(0), light(1), light(2))) < 1e-4f);
            ASSERT_EQ(cells.weight[i], group.count * (smooth ? 2.0f : 1.0f));
        }
    }
}

TEST(palette_tracker, a_background_covers_most_of_the_first_row)
{
    TestImage image(9, 2);
    image.fill(1, 2, 3, 77);
    ASSERT_TRUE(palette::find_background(image.view()) == 0x030201u);
    for (uint32_t x = 1; x < 5; x++)
    {
        image.set(x, 0, 9, 9, 9);
    }
    ASSERT_TRUE(palette::find_background(image.view()) == 0x030201u);
    image.set(5, 0, 9, 9, 9);
    ASSERT_FALSE(palette::find_background(image.view()).has_value());
    ASSERT_FALSE(palette::find_background(render::Image{}).has_value());
}

TEST(palette_tracker, a_moving_picture_gets_the_palette_of_the_one_before)
{
    const TestImage first = shades(255, 40);
    const TestImage second = shades(250, 45);
    const TestImage third = shades(245, 50);
    palette::Tracker tracker(as_code);
    const std::vector<Color> own = tracker.follow(first.view(), BACKGROUND, 32, nullptr).colors;
    ASSERT_FALSE(tracker.fits_next());
    ASSERT_EQ(own.size(), 32u);
    ASSERT_TRUE(own[0] == (Color{ 16, 24, 32 }));

    const Palette &shown = tracker.follow(second.view(), BACKGROUND, 32, nullptr);
    ASSERT_TRUE(shown.colors == own);
    ASSERT_TRUE(tracker.fits_next());
    tracker.fit_next(second.view());
    // Readers of the palette may still be at work.
    ASSERT_TRUE(shown.colors == own);

    const Palette next = tracker.follow(third.view(), BACKGROUND, 32, nullptr);
    ASSERT_FALSE(next.colors == own);
    ASSERT_TRUE(error_of(next, second) < 0.9f * error_of(palette_for(first, BACKGROUND, 32), second));
    ASSERT_TRUE(error_of(next, second) < 1.3f * error_of(palette_for(second, BACKGROUND, 32), second));
}

TEST(palette_tracker, a_cut_or_another_background_does_not_wait)
{
    const TestImage red = shades(255, 20);
    const TestImage blue = shades(20, 255);
    for (const int kind : { 0, 1, 2, 3 })
    {
        palette::Tracker tracker(as_code);
        (void)tracker.follow(red.view(), BACKGROUND, 32, nullptr);
        (void)tracker.follow(red.view(), BACKGROUND, 32, nullptr);
        tracker.fit_next(red.view());
        const TestImage &next = kind == 0 ? blue : red;
        std::optional<uint32_t> background = BACKGROUND;
        if (kind == 1)
        {
            background = 0x112233;
        }
        else if (kind == 2)
        {
            background = std::nullopt;
        }
        else if (kind == 3)
        {
            tracker.restart();
        }
        const Palette &colors = tracker.follow(next.view(), background, 32, nullptr);
        ASSERT_FALSE(tracker.fits_next());
        ASSERT_TRUE(colors.background == background);
        ASSERT_TRUE(error_of(colors, next) < 1.1f * error_of(palette_for(next, background, 32), next));
    }
}

// Right behind a palette that did not wait, and together with another size.
TEST(palette_tracker, a_cut_is_seen_at_any_moment)
{
    const TestImage red = shades(255, 20);
    const TestImage blue = shades(20, 255);
    TestImage small(150, 100);
    for (uint32_t y = 0; y < small.height; y++)
    {
        for (uint32_t x = 0; x < small.width; x++)
        {
            set(small, x, y, palette::pixel_at(blue.at(0, 2 * y), size_t{ 2 } * x));
        }
    }
    for (const int before : { 1, 2 })
    {
        for (const bool resized : { false, true })
        {
            const TestImage &next = resized ? small : blue;
            palette::Tracker tracker(as_code);
            for (int i = 0; i < before; i++)
            {
                (void)tracker.follow(red.view(), BACKGROUND, 32, nullptr);
            }
            if (tracker.fits_next())
            {
                tracker.fit_next(red.view());
            }
            const Palette &colors = tracker.follow(next.view(), BACKGROUND, 32, nullptr);
            ASSERT_FALSE(tracker.fits_next());
            ASSERT_TRUE(error_of(colors, next) < 1.1f * error_of(palette_for(next, BACKGROUND, 32), next));
        }
    }
}

TEST(palette_tracker, what_appears_before_an_empty_background_does_not_wait)
{
    TestImage empty(300, 200);
    empty.fill(16, 24, 32);
    const TestImage next = shades(255, 20);
    palette::Tracker tracker(as_code);
    for (int i = 0; i < 3; i++)
    {
        (void)tracker.follow(empty.view(), BACKGROUND, 32, nullptr);
        if (tracker.fits_next())
        {
            tracker.fit_next(empty.view());
        }
    }
    const Palette &colors = tracker.follow(next.view(), BACKGROUND, 32, nullptr);
    ASSERT_FALSE(tracker.fits_next());
    ASSERT_TRUE(error_of(colors, next) < 1.1f * error_of(palette_for(next, BACKGROUND, 32), next));
}

TEST(palette_tracker, never_more_colors_than_asked_for)
{
    // Without a background and with one.
    TestImage noise(300, 200);
    TestImage behind(300, 200);
    std::mt19937_64 random = repeatable();
    for (uint32_t y = 0; y < noise.height; y++)
    {
        for (uint32_t x = 0; x < noise.width; x++)
        {
            const auto pixel = static_cast<uint32_t>(random()) & 0xFFFFFFu;
            set(noise, x, y, pixel);
            set(behind, x, y, y == 0 ? BACKGROUND : pixel);
        }
    }
    TestImage empty(300, 200);
    empty.fill(16, 24, 32);
    for (const size_t count : { size_t{ 32 }, palette::MAX_COLORS })
    {
        palette::Tracker tracker(as_code);
        ASSERT_EQ(tracker.follow(noise.view(), std::nullopt, count, nullptr).colors.size(), count);
        ASSERT_EQ(tracker.still(noise.view(), std::nullopt, count, nullptr).colors.size(), count);
        // A picture without anything to fit keeps the colors it has, but the background needs one of them.
        const Palette &colors = tracker.follow(empty.view(), BACKGROUND, count, nullptr);
        ASSERT_EQ(colors.colors.size(), count);
        ASSERT_TRUE(colors.background == BACKGROUND);
        ASSERT_EQ(tracker.still(behind.view(), BACKGROUND, count, nullptr).colors.size(), count);
        ASSERT_EQ(tracker.follow(behind.view(), BACKGROUND, count, nullptr).colors.size(), count);
        // A palette fitted for more must not come late.
        ASSERT_EQ(tracker.follow(behind.view(), BACKGROUND, count, nullptr).colors.size(), count);
        tracker.fit_next(behind.view());
        ASSERT_EQ(tracker.follow(behind.view(), BACKGROUND, 16, nullptr).colors.size(), 16u);
    }
}

TEST(palette_tracker, a_still_picture_does_not_disturb_the_moving_ones)
{
    const TestImage image = shades(255, 40);
    palette::Tracker tracker(as_code);
    const std::vector<Color> moving = tracker.follow(image.view(), BACKGROUND, 32, nullptr).colors;
    const Palette &still = tracker.still(image.view(), BACKGROUND, 250, nullptr);
    ASSERT_TRUE(still.colors.size() > moving.size() && still.colors.size() <= 250);
    ASSERT_FALSE(tracker.fits_next());
    const Palette &after = tracker.follow(image.view(), BACKGROUND, 32, nullptr);
    ASSERT_EQ(after.colors.size(), moving.size());
    size_t kept = 0;
    for (const Color color : moving)
    {
        kept += static_cast<size_t>(std::ranges::count(after.colors, color));
    }
    ASSERT_TRUE(kept >= 24);
}

TEST(palette_tracker, a_picture_of_background_only_still_has_a_color)
{
    TestImage image(40, 40);
    image.fill(16, 24, 32);
    palette::Tracker tracker(as_code);
    ASSERT_EQ(tracker.follow(image.view(), BACKGROUND, 32, nullptr).colors.size(), 2u);
    ASSERT_EQ(tracker.still(image.view(), BACKGROUND, 32, nullptr).colors.size(), 2u);
}
