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
        constexpr uint32_t FINE = 1u << 24u;
        constexpr uint32_t COARSE = 1u << 25u;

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

    void Cells::clear()
    {
        L.clear();
        a.clear();
        b.clear();
        weight.clear();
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

    bool Sample::gather(uint32_t key, uint32_t pixel, std::vector<uint32_t> &used, size_t most)
    {
        uint32_t index = (key * 0x9E3779B1u) >> (32u - SLOT_BITS);
        while (m_slots[index].key != key)
        {
            if (m_slots[index].key == 0)
            {
                if (used.size() == most)
                {
                    return false;
                }
                m_slots[index].key = key;
                used.push_back(index);
                break;
            }
            index = (index + 1) & ((1u << SLOT_BITS) - 1);
        }
        Slot &slot = m_slots[index];
        slot.count++;
        slot.red += red(pixel);
        slot.green += green(pixel);
        slot.blue += blue(pixel);
        return true;
    }

    void Sample::collect(std::vector<uint32_t> &used, float weight)
    {
        for (const uint32_t index : used)
        {
            Slot &slot = m_slots[index];
            const float share = 1.0f / static_cast<float>(slot.count);
            const auto light = [share](uint32_t sum) { return linear_light_at(static_cast<float>(sum) * share).value; };
            m_cells.add(
                cielab_from_linear(light(slot.red), light(slot.green), light(slot.blue)),
                static_cast<float>(slot.count) * weight
            );
            slot = {};
        }
        used.clear();
    }

    void Sample::read(const render::Image &picture, std::optional<uint32_t> background)
    {
        place(picture.width, picture.height);
        for (const Position at : m_positions)
        {
            const uint32_t pixel = pixel_at(picture.row(at.y), at.x);
            if (pixel == background)
            {
                continue;
            }
            // Cells are 2 codes wide in smooth areas and 4 elsewhere.
            if (is_smooth(picture, at.x, at.y) && gather(FINE | ((pixel >> 1u) & 0x7F7F7Fu), pixel, m_fine, MOST_FINE))
            {
                continue;
            }
            gather(COARSE | ((pixel >> 2u) & 0x3F3F3Fu), pixel, m_coarse, MOST);
        }
        m_cells.clear();
        collect(m_coarse, 1.0f);
        collect(m_fine, SMOOTH_WEIGHT);
    }

    std::optional<float>
    Sample::error(const render::Image &picture, const Palette &palette, platform::ThreadPool *pool) const
    {
        if (picture.width != m_width || picture.height != m_height)
        {
            return std::nullopt;
        }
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
