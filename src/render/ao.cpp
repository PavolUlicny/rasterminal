#include "src/render/ao.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace render
{
    uint32_t ao_noise_index(uint32_t x, uint32_t y)
    {
        uint32_t px = x % AO_NOISE_SIZE;
        uint32_t py = y % AO_NOISE_SIZE;
        uint32_t index = 0;
        for (uint32_t level = AO_NOISE_SIZE / 2; level > 0; level /= 2)
        {
            const uint32_t rx = (px & level) != 0 ? 1U : 0U;
            const uint32_t ry = (py & level) != 0 ? 1U : 0U;
            index += level * level * ((3U * rx) ^ ry);
            if (ry == 0)
            {
                if (rx == 1)
                {
                    px = AO_NOISE_SIZE - 1 - px;
                    py = AO_NOISE_SIZE - 1 - py;
                }
                const uint32_t t = px;
                px = py;
                py = t;
            }
        }
        return index;
    }

    std::array<float, 2> ao_noise(uint32_t index)
    {
        // The plastic constant's R2 steps, from 0.5 as XeGTAO starts.
        const auto i = static_cast<double>(index);
        const double a = (i * 0.75487766624669276005) + 0.5;
        const double b = (i * 0.5698402909980532659114) + 0.5;
        return { static_cast<float>(a - std::floor(a)), static_cast<float>(b - std::floor(b)) };
    }

    std::vector<std::array<float, 2>> ao_directions(uint32_t slices)
    {
        std::vector<std::array<float, 2>> out;
        out.reserve(size_t{ AO_NOISE_COUNT } * slices);
        for (uint32_t index = 0; index < AO_NOISE_COUNT; ++index)
        {
            const auto noise = static_cast<double>(ao_noise(index)[0]);
            for (uint32_t slice = 0; slice < slices; ++slice)
            {
                const double phi =
                    (static_cast<double>(slice) + noise) / static_cast<double>(slices) * std::numbers::pi;
                out.push_back({ static_cast<float>(std::cos(phi)), static_cast<float>(std::sin(phi)) });
            }
        }
        return out;
    }
} // namespace render
