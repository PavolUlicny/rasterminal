#include "src/prep/panorama.h"

#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace prep
{
    namespace
    {
        float in_range(float c)
        {
            return c > 0.0f ? std::min(c, RGB9E5_MAX) : 0.0f;
        }

        // `x` in [0, 512] rounded half up. x + 0.5 would round first and carry values just below a
        // half up.
        uint32_t round_half_up(float x)
        {
            const auto whole = static_cast<uint32_t>(x);
            return whole + (x - static_cast<float>(whole) >= 0.5f ? 1U : 0U);
        }

        // `row`, `count` texels long, averaged over `box` texels around each texel, wrapping; `box`
        // is above 1 and at most `count`.
        void widen_row(const vec3 *row, size_t count, double box, vec3 *out)
        {
            // Texels wholly inside the box on each side of the center one, and the share of the next.
            const double side = (box - 1.0) * 0.5;
            const auto whole = static_cast<size_t>(side);
            const auto share = static_cast<float>(side - std::floor(side));
            const auto scale = static_cast<float>(1.0 / box);
            for (size_t x = 0; x < count; ++x)
            {
                vec3 sum = row[x];
                for (size_t i = 1; i <= whole; ++i)
                {
                    sum += row[(x + i) % count] + row[(x + count - i) % count];
                }
                sum += (row[(x + whole + 1) % count] + row[(x + (2 * count) - whole - 1) % count]) * share;
                out[x] = sum * scale;
            }
        }
    } // namespace

    uint32_t rgb9e5(const vec3 &color)
    {
        const float r = in_range(color.x);
        const float g = in_range(color.y);
        const float b = in_range(color.z);
        const float largest = std::max({ r, g, b });
        const uint32_t biased = std::bit_cast<uint32_t>(largest) >> 23U;
        uint32_t exponent = biased > 111U ? biased - 111U : 0U;
        // 1 over the step 2^(exponent - 24).
        auto scale = std::bit_cast<float>((151U - exponent) << 23U);
        if (round_half_up(largest * scale) >= 512U)
        {
            ++exponent;
            scale *= 0.5f;
        }
        return round_half_up(r * scale) | (round_half_up(g * scale) << 9U) | (round_half_up(b * scale) << 18U) |
               (exponent << 27U);
    }

    vec3 rgb9e5_unpack(uint32_t word)
    {
        const auto step = std::bit_cast<float>(((word >> 27U) + 103U) << 23U);
        const auto channel = [&](uint32_t shift) { return static_cast<float>((word >> shift) & 511U) * step; };
        return { channel(0), channel(9), channel(18) };
    }

    Panorama panorama_layout(uint32_t width, uint32_t height)
    {
        Panorama out;
        size_t first = 0;
        for (;;)
        {
            out.levels.push_back({ width, height, first });
            first += size_t{ width } * height;
            if (width == 1 && height == 1)
            {
                break;
            }
            width = std::max(1U, width / 2);
            height = std::max(1U, height / 2);
        }
        out.texels.resize(first);
        return out;
    }

    void store_level(Panorama &panorama, size_t level, const Equirect &image, platform::ThreadPool *pool)
    {
        const size_t width = image.width;
        uint32_t *texels = panorama.texels.data() + panorama.levels[level].first;
        const double joined = std::min(std::exp2(static_cast<double>(level)), static_cast<double>(width));
        for_rows(
            pool, image.height, image.width,
            [&](size_t begin, size_t end)
            {
                std::vector<vec3> widened(level == 0 ? 0 : width);
                for (size_t y = begin; y < end; ++y)
                {
                    const vec3 *row = image.texels.data() + (y * width);
                    const double theta = std::numbers::pi * (static_cast<double>(y) + 0.5) / image.height;
                    const double box = std::min(1.0 / std::sin(theta), joined);
                    if (box > 1.0)
                    {
                        widen_row(row, width, box, widened.data());
                        row = widened.data();
                    }
                    for (size_t x = 0; x < width; ++x)
                    {
                        texels[(y * width) + x] = rgb9e5(row[x]);
                    }
                }
            }
        );
    }
} // namespace prep
