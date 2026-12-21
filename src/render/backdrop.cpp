#include "src/render/backdrop.h"

#include "src/math/linalg.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

namespace render
{
    uint32_t backdrop_chain_top(uint32_t width, uint32_t height) noexcept
    {
        return static_cast<uint32_t>(std::bit_width(std::max(width, height))) - 1;
    }

    BackdropLayout backdrop_layout(
        uint32_t width, uint32_t height, uint32_t capacity_width, uint32_t capacity_height, uint32_t count
    ) noexcept
    {
        assert(width >= 1 && height >= 1 && width <= capacity_width && height <= capacity_height);
        assert(count <= backdrop_chain_top(capacity_width, capacity_height) + 1 && count <= BACKDROP_MAX_LEVELS);
        BackdropLayout layout;
        layout.count = count;
        for (uint32_t k = 0; k < count; ++k)
        {
            const uint32_t stride = std::max(capacity_width >> k, 1U);
            layout.levels[k] = {
                .offset = static_cast<uint32_t>(layout.texels),
                .width = std::max(width >> k, 1U),
                .height = std::max(height >> k, 1U),
                .stride = stride,
            };
            layout.texels += uint64_t{ stride } * std::max(capacity_height >> k, 1U);
        }
        assert(layout.texels <= std::numeric_limits<uint32_t>::max());
        return layout;
    }

    float backdrop_width_scale(uint32_t width) noexcept
    {
        return static_cast<float>(width) / 1024.0f;
    }

    uint32_t backdrop_r_min(float width_scale, uint32_t top) noexcept
    {
        // backdrop_lod in double. A backend's float lod at a code near the threshold may round to
        // the other side of it; the decision compares codes against this one value, so the
        // backends still agree on which nodes refract.
        const double tent = std::log2(5.0 / 3.0) / 2.0;
        for (uint32_t code = 0; code < 256; ++code)
        {
            const double roughness = static_cast<double>(code) / 255.0;
            const double footprint = 1.0 + (static_cast<double>(width_scale) * (std::exp2(10.0 * roughness) - 1.0));
            const double lod = std::clamp(std::log2(footprint) - tent, 0.0, static_cast<double>(top));
            if (lod >= static_cast<double>(BACKDROP_MIN_LOD))
            {
                return code;
            }
        }
        return 256;
    }

    BackdropGuard backdrop_guard(const mat4 &projection, float scene_diameter) noexcept
    {
        // Clip z and w of a view-space point at depth z are p22 z + p32 and p23 z + p33 (m[column][row]),
        // so device depth d = clip z / clip w gives view depth -z = (p32 - p33 d) / (p22 - p23 d).
        const auto &m = projection.m;
        BackdropGuard guard;
        guard.terms = { -m[3][3], m[3][2], -m[2][3], m[2][2] };
        if (m[2][3] == 0.0f)
        {
            guard.eps_offset = std::max(1e-6f * scene_diameter, std::numeric_limits<float>::min());
        }
        else
        {
            guard.eps_scale = 1e-3f;
        }
        return guard;
    }
} // namespace render
