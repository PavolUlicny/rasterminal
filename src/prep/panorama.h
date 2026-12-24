#pragma once

// The background's panorama: RGB9E5 texels and the mip chain built from float levels.

#include "src/math/linalg.h"
#include "src/prep/cube_map.h"
#include "src/prep/prepared_scene.h"

#include <cstddef>
#include <cstdint>

namespace platform
{
    class ThreadPool;
} // namespace platform

namespace prep
{
    // The largest RGB9E5 value, 511/512 of 2^16.
    inline constexpr float RGB9E5_MAX = 65408.0f;

    // Radiance as an RGB9E5 word, rounded as rgb9e5_pack of the shaders: values above RGB9E5_MAX
    // clamp, negative values and NaN give 0.
    [[nodiscard]] uint32_t rgb9e5(const vec3 &color);
    [[nodiscard]] vec3 rgb9e5_unpack(uint32_t word);

    // The full chain for a level 0 of width by height, its texels sized and zero.
    [[nodiscard]] Panorama panorama_layout(uint32_t width, uint32_t height);

    // Stores `image` as level `level`, whose size it has. Texels near a pole span less of the
    // azimuth's angle than those at the horizon, so a level built by halving is still too sharp
    // along u there: levels above 0 are averaged along each row over the texels that cover a horizon
    // texel's angle, at most the 2^level that halving joined. Build the next level from `image`, not
    // from what is stored. The pool runs rows; the result does not depend on it.
    void store_level(Panorama &panorama, size_t level, const Equirect &image, platform::ThreadPool *pool);
} // namespace prep
