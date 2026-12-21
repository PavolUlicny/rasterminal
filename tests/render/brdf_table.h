#pragma once

#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace render_test
{
    // The split-sum table's (scale, bias) as the shaders read it: bilinear at (u, v) with clamped
    // edges, texel centers at (i + 0.5) / size, row 0 at v = 0.
    inline std::array<double, 2> table_at(const prep::PreparedImage &table, double u, double v)
    {
        const auto width = static_cast<int>(table.levels[0].width);
        const auto height = static_cast<int>(table.levels[0].height);
        const auto channel = [&](int x, int y, size_t c)
        {
            const size_t texel = (static_cast<size_t>(std::clamp(y, 0, height - 1)) * static_cast<size_t>(width)) +
                                 static_cast<size_t>(std::clamp(x, 0, width - 1));
            uint16_t half = 0;
            std::memcpy(&half, table.texels.data() + (texel * 8) + (c * 2), sizeof(half));
            return static_cast<double>(prep::half_to_float(half));
        };
        const double fx = (u * width) - 0.5;
        const double fy = (v * height) - 0.5;
        const int x0 = static_cast<int>(std::floor(fx));
        const int y0 = static_cast<int>(std::floor(fy));
        const double ax = fx - x0;
        const double ay = fy - y0;
        std::array<double, 2> out{};
        for (size_t c = 0; c < 2; ++c)
        {
            out.at(c) = ((1.0 - ay) * (((1.0 - ax) * channel(x0, y0, c)) + (ax * channel(x0 + 1, y0, c)))) +
                        (ay * (((1.0 - ax) * channel(x0, y0 + 1, c)) + (ax * channel(x0 + 1, y0 + 1, c))));
        }
        return out;
    }
} // namespace render_test
