#pragma once

// The refraction backdrop's host-side values: the layout of its mip chain in one buffer and the
// per-frame terms the backends read, computed once so both backends use the same numbers. The
// per-pixel formulas are in src/render/shaders/shared/backdrop.slang.

#include "src/math/linalg.h"
#include "src/prep/material.h"

#include <array>
#include <cstdint>

namespace render
{
    // Levels a chain can have: enough for a level 0 up to 65535 texels on a side.
    inline constexpr uint32_t BACKDROP_MAX_LEVELS = 16;

    // A backend's backdrop per render pixel, in scenes that can refract: a level-0 texel of 8 bytes
    // and a 4-byte depth, and the higher levels' third of a texel, rounded up.
    inline constexpr uint32_t BACKDROP_BYTES_PER_PIXEL = 15;

    // The level a node's blur must reach for it to refract by roughness alone.
    inline constexpr float BACKDROP_MIN_LOD = 1.0f / 64.0f;

    // One level of the chain. Every level lives in one buffer of texels of two 32-bit words each,
    // RGB9E5 radiance then 10-bit transmittance (backdrop.slang); texel (x, y) of a level is
    // entry offset + y stride + x, words 2 (offset + y stride + x) and the one after. The layout
    // matches a std430 struct of four uints, so a GPU storage buffer and a CPU array hold it alike.
    struct BackdropLevel
    {
        uint32_t offset = 0; // texels before the level's first
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t stride = 0; // texels from one row to the next, at least width
    };
    static_assert(sizeof(BackdropLevel) == 16);

    // The last level of a full chain over a width x height level 0, where both axes are one texel:
    // level k has max(1, width >> k) x max(1, height >> k) texels. Both sizes at least 1.
    [[nodiscard]] uint32_t backdrop_chain_top(uint32_t width, uint32_t height) noexcept;

    struct BackdropLayout
    {
        std::array<BackdropLevel, BACKDROP_MAX_LEVELS> levels{};
        uint32_t count = 0;
        uint64_t texels = 0; // the buffer's size in texels
    };

    // Levels 0 to count - 1 of a chain over a width x height frame, placed as a chain over the
    // capacity's sizes: offsets and strides follow the capacity, so the buffer need not move while
    // the frame stays within it, and widths and heights follow the frame. The frame's sizes are at
    // most the capacity's, all at least 1, and count is at most the capacity chain's top plus 1.
    [[nodiscard]] BackdropLayout backdrop_layout(
        uint32_t width, uint32_t height, uint32_t capacity_width, uint32_t capacity_height, uint32_t count
    ) noexcept;

    // backdrop_lod's width_scale for a backdrop `width` texels wide: its width over 1024.
    [[nodiscard]] float backdrop_width_scale(uint32_t width) noexcept;

    // The 8-bit code a node stores for a blur or a coverage `x` in [0, 1], as both backends round
    // it: floor(x 255 + 0.5) in float, NaN to 0.
    [[nodiscard]] uint32_t backdrop_code(float x) noexcept;

    // backdrop_lod of roughness code / 255 at `width_scale` and chain top `top`, in double.
    [[nodiscard]] double backdrop_code_lod(uint32_t code, float width_scale, uint32_t top) noexcept;

    // The smallest 8-bit transmission roughness code whose backdrop_lod (roughness code / 255) at
    // `width_scale` and chain top `top` reaches BACKDROP_MIN_LOD, or 256 when none does.
    [[nodiscard]] uint32_t backdrop_r_min(float width_scale, uint32_t top) noexcept;

    // What a frame of a width x height render builds for refraction, the same on both backends.
    // The caller also skips the backdrop in styles other than PBR and in frames without blend draws.
    struct BackdropPlan
    {
        // Some node can refract: the scene has a volume, or its largest blur's code reaches r_min.
        bool refract = false;
        uint32_t chain_top = 0;
        // The last level built: the chain's with dispersion, whose samples may lie any distance apart, else
        // the largest blur's lod rounded up, 0 when it is below BACKDROP_MIN_LOD. A node whose code rounds above the
        // scene's largest still finds it.
        uint32_t built_top = 0;
        float width_scale = 0.0f;
        uint32_t r_min = 256;
    };
    [[nodiscard]] BackdropPlan
    plan_backdrop(const prep::TransmissionFacts &facts, bool textures, uint32_t width, uint32_t height) noexcept;

    // depth_guard's terms for a frame: the projection's device depth to view depth, (a, b, c, e)
    // with view depth (a d + b) / (c d + e), and its eps, eps_scale times the node's view depth plus
    // eps_offset: 1e-3 of the view depth in perspective views, 1e-6 of the scene's bounding diameter
    // in orthographic ones, whose view depths can be 0 or negative. Always positive.
    struct BackdropGuard
    {
        std::array<float, 4> terms{};
        float eps_scale = 0.0f;
        float eps_offset = 0.0f;
    };
    [[nodiscard]] BackdropGuard backdrop_guard(const mat4 &projection, float scene_diameter) noexcept;
} // namespace render
