#include "src/output/palette/sample.h"

#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cielab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace palette
{
    namespace
    {
        constexpr uint32_t SLOT_BITS = 16; // twice as many slots as pixels
        static_assert(size_t{ 1 } << SLOT_BITS >= 2 * Sample::MOST);
        // The fit's time follows the number of cells, so beyond this smooth areas share the coarse ones.
        constexpr size_t MOST_FINE = 6144;
        // Banding shows most in smooth areas.
        constexpr float SMOOTH_WEIGHT = 2.0f;
        constexpr uint32_t SMOOTH = 1u << 24u; // above a pixel's codes
        constexpr uint32_t FINE = 1u << 24u;   // above a key's
        constexpr uint32_t COARSE = 1u << 25u;
        static_assert(Sample::MOST < 0xFFFF);
        // The pixels are far apart, so each would wait for the memory. This many are asked for ahead.
        constexpr size_t AHEAD = 16;

        constexpr size_t READ = 1024;     // pixels of a task
        constexpr size_t CONVERTED = 256; // groups of a task

        constexpr size_t TESTED = 1536;
        constexpr int LEAST_TESTED = 32;

        // Mixes the bits (lowbias32), so that periodic patterns cannot line up with the sample.
        uint32_t scatter(uint32_t value) noexcept
        {
            value ^= value >> 16u;
            value *= 0x7FEB352Du;
            value ^= value >> 15u;
            value *= 0x846CA68Bu;
            value ^= value >> 16u;
            return value;
        }

        bool is_smooth(const render::Image &picture, uint32_t x, uint32_t y) noexcept
        {
            if (x < 2 || y < 2 || x + 2 >= picture.width || y + 2 >= picture.height)
            {
                return false;
            }
            const auto at = [&picture](uint32_t px, uint32_t py) { return green(pixel_at(picture.row(py), px)); };
            const std::array<uint32_t, 5> codes = { at(x, y), at(x - 2, y), at(x + 2, y), at(x, y - 2), at(x, y + 2) };
            const auto [low, high] = std::ranges::minmax(codes);
            return high - low <= SMOOTH_RANGE;
        }

        // What is_smooth reads, in rows that all exist.
        void fetch(const render::Image &picture, uint32_t x, uint32_t y) noexcept
        {
            for (const uint32_t row : { std::max(y, 2u) - 2, y, std::min(y + 2, picture.height - 1) })
            {
                __builtin_prefetch(picture.row(row) + (size_t{ x } * 4));
            }
        }

        float nearest_distance(Lab color, const Palette &palette) noexcept
        {
            float nearest = std::numeric_limits<float>::max();
            for (size_t j = palette.first(); j < palette.colors.size(); j++)
            {
                nearest = std::min(nearest, squared_distance(palette.lab[j], color));
            }
            return std::sqrt(nearest);
        }
    } // namespace

    void Cells::resize(size_t count)
    {
        for (std::vector<float> *values : { &L, &a, &b, &weight })
        {
            values->resize(count);
        }
    }

    void Cells::set(size_t index, Lab color, float how_much) noexcept
    {
        L[index] = color.L;
        a[index] = color.a;
        b[index] = color.b;
        weight[index] = how_much;
    }

    void Cells::add(Lab color, float how_much)
    {
        L.push_back(color.L);
        a.push_back(color.a);
        b.push_back(color.b);
        weight.push_back(how_much);
    }

    Sample::Sample() : m_slots(size_t{ 1 } << SLOT_BITS) {}

    // One pixel from each square of the smallest size that leaves at most MOST of them.
    void Sample::place(uint32_t width, uint32_t height)
    {
        if (width == m_width && height == m_height)
        {
            return;
        }
        m_width = width;
        m_height = height;
        m_positions.clear();
        const auto squares = [&](size_t side) -> size_t
        { return ((width + side - 1) / side) * ((height + side - 1) / side); };
        uint32_t side = 1;
        while (squares(side) > MOST)
        {
            side++;
        }
        m_positions.reserve(squares(side));
        for (uint32_t y = 0; y < height; y += side)
        {
            for (uint32_t x = 0; x < width; x += side)
            {
                const uint32_t random = scatter(((y / side) * 0x9E3779B1u) ^ ((x / side) * 0x85EBCA77u));
                m_positions.push_back({ .x = x + ((random >> 16u) % std::min(side, width - x)),
                                        .y = y + ((random & 0xFFFFu) % std::min(side, height - y)) });
            }
        }
    }

    bool Sample::gather(uint32_t key, uint32_t pixel, Groups &groups, size_t most)
    {
        uint32_t slot = (key * 0x9E3779B1u) >> (32u - SLOT_BITS);
        while (m_slots[slot] != 0)
        {
            const size_t at = size_t{ m_slots[slot] } - 1;
            if (at < groups.size() && groups[at].key == key)
            {
                break;
            }
            slot = (slot + 1) & ((1u << SLOT_BITS) - 1);
        }
        if (m_slots[slot] == 0)
        {
            if (groups.size() == most)
            {
                return false;
            }
            groups.push_back({ .key = key });
            m_slots[slot] = static_cast<uint16_t>(groups.size());
        }
        Group &group = groups[size_t{ m_slots[slot] } - 1];
        group.count++;
        group.red += red(pixel);
        group.green += green(pixel);
        group.blue += blue(pixel);
        return true;
    }

    void Sample::convert(platform::ThreadPool *pool)
    {
        m_cells.resize(m_coarse.size() + m_fine.size());
        output::detail::for_ranges(
            pool, m_cells.size(), CONVERTED,
            [this](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t i = begin; i < end; i++)
                {
                    const bool fine = i >= m_coarse.size();
                    const Group &group = fine ? m_fine[i - m_coarse.size()] : m_coarse[i];
                    const float share = 1.0f / static_cast<float>(group.count);
                    const auto light = [share](uint32_t sum)
                    { return linear_light_at(static_cast<float>(sum) * share).value; };
                    m_cells.set(
                        i, cielab_from_linear(light(group.red), light(group.green), light(group.blue)),
                        static_cast<float>(group.count) * (fine ? SMOOTH_WEIGHT : 1.0f)
                    );
                }
            }
        );
    }

    void Sample::read(const render::Image &picture, std::optional<uint32_t> background, platform::ThreadPool *pool)
    {
        place(picture.width, picture.height);
        std::ranges::fill(m_slots, uint16_t{ 0 });
        m_coarse.clear();
        m_fine.clear();
        m_pixels.resize(m_positions.size());
        output::detail::for_ranges(
            pool, m_positions.size(), READ,
            [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t i = begin; i < end; i++)
                {
                    if (i + AHEAD < end)
                    {
                        fetch(picture, m_positions[i + AHEAD].x, m_positions[i + AHEAD].y);
                    }
                    const Position at = m_positions[i];
                    const uint32_t pixel = pixel_at(picture.row(at.y), at.x);
                    m_pixels[i] = pixel | (is_smooth(picture, at.x, at.y) ? SMOOTH : 0);
                }
            }
        );
        for (const uint32_t marked : m_pixels)
        {
            const uint32_t pixel = marked & ~SMOOTH;
            if (pixel == background)
            {
                continue;
            }
            // Cells are 2 codes wide in smooth areas and 4 elsewhere.
            if (marked != pixel && gather(FINE | ((pixel >> 1u) & 0x7F7F7Fu), pixel, m_fine, MOST_FINE))
            {
                continue;
            }
            gather(COARSE | ((pixel >> 2u) & 0x3F3F3Fu), pixel, m_coarse, MOST);
        }
        convert(pool);
    }

    std::optional<float> Sample::error(const render::Image &picture, const Palette &palette, platform::ThreadPool *pool)
    {
        place(picture.width, picture.height);
        const size_t step = std::max<size_t>(1, m_positions.size() / TESTED);
        const size_t tested = (m_positions.size() + step - 1) / step;
        // Added up per block, so that the sum does not depend on the threads.
        struct Sum
        {
            double distance = 0.0;
            int count = 0;
        };
        constexpr size_t BLOCK = 128;
        std::array<Sum, (2 * TESTED / BLOCK) + 1> sums{};
        output::detail::for_ranges(
            pool, tested, BLOCK,
            [&](size_t begin, size_t end, size_t /*slot*/)
            {
                Sum sum;
                for (size_t i = begin; i < end; i++)
                {
                    const Position at = m_positions[i * step];
                    const uint32_t pixel = pixel_at(picture.row(at.y), at.x);
                    if (pixel != palette.background)
                    {
                        sum.distance += static_cast<double>(nearest_distance(lab_of_pixel(pixel), palette));
                        sum.count++;
                    }
                }
                sums[begin / BLOCK] = sum;
            }
        );
        Sum all;
        for (const Sum &sum : sums)
        {
            all.distance += sum.distance;
            all.count += sum.count;
        }
        if (all.count < LEAST_TESTED)
        {
            return std::nullopt;
        }
        return static_cast<float>(all.distance / all.count);
    }
} // namespace palette
