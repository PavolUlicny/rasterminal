#pragma once

// Float cube maps and equirectangular images for environment preparation. Linear RGB,
// full float range; only the stored PreparedImage is half float.

#include "src/math/linalg.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace platform
{
    class ThreadPool;
} // namespace platform

namespace prep
{
    // Row-major, top row first, as scene::Image stores it.
    struct Equirect
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<vec3> texels;
    };

    // Face-major levels: level k is 6 faces of size(k) by size(k), +X -X +Y -Y +Z -Z, each
    // row-major with the first row at t = 0.
    struct FloatCube
    {
        std::vector<std::vector<vec3>> levels;
        uint32_t size = 0; // of level 0

        [[nodiscard]] uint32_t level_size(size_t level) const { return std::max<uint32_t>(1, size >> level); }
    };

    struct CubeCoord
    {
        uint32_t face = 0;
        float s = 0.0f; // [0, 1] across the face, as the sampler addresses it
        float t = 0.0f;
    };

    // The Khronos glTF Sample Viewer's panorama mapping (source/shaders/panorama_to_cubemap.frag,
    // dirToUV, with its cube render and the unflipped panorama upload folded in): +X at the
    // image's horizontal center, +Z a quarter turn to the right of it, +Y on the top row. `d` is
    // a unit vector; v = 0 is the top edge of the image.
    [[nodiscard]] vec2 equirect_uv(const vec3 &d);

    // The Vulkan spec's cube face selection ("Cube Map Face Selection": sc, tc and ma per
    // major axis), which the GPU samples with. `d` need not be unit length.
    [[nodiscard]] CubeCoord cube_coord(const vec3 &d);

    // The inverse: an unnormalized direction through face coordinates sc, tc in [-1, 1].
    [[nodiscard]] vec3 cube_direction(uint32_t face, float sc, float tc);

    // The unit direction through the center of texel (x, y) of a face of `size` texels.
    [[nodiscard]] vec3 cube_texel_direction(uint32_t size, uint32_t face, uint32_t x, uint32_t y);

    // Bilinear, wrapping in u and clamping in v.
    [[nodiscard]] vec3 sample_equirect(const Equirect &image, vec2 uv);

    // Directions or colors sampled together, one per lane, as arrays a compiler vectorizes.
    inline constexpr size_t LANES = 8;
    using Lanes = std::array<float, LANES>;
    struct Vec3Lanes
    {
        Lanes x{}, y{}, z{};
    };

    // Bilinear within one level. A tap past a face edge reads the neighbor face's texel, so the
    // filter is continuous across seams; at a corner the missing fourth texel repeats a neighbor.
    // The lanes form reads each lane's direction with the arithmetic of the single one, operation
    // for operation.
    [[nodiscard]] vec3 sample_cube(const FloatCube &cube, size_t level, const vec3 &d);
    [[nodiscard]] Vec3Lanes sample_cube(const FloatCube &cube, size_t level, const Vec3Lanes &d);

    struct FaceTexel
    {
        uint32_t face = 0;
        uint32_t x = 0;
        uint32_t y = 0;
    };

    // The texel sample_cube reads for a tap at (x, y) of `face` in a level `size` texels square.
    // x and y may be one past an edge; such a tap reads the neighbor face's texel that covers the
    // direction through the tap's center.
    [[nodiscard]] FaceTexel edge_texel(uint32_t size, uint32_t face, int64_t x, int64_t y);

    // A cube's levels from some first level on, each face with a one-texel border holding what
    // sample_cube reads past its edges, so a bilinear read needs no edge test. A face of level k is
    // level_size(k) + 2 texels square, row-major, with the cube's texel (x, y) at (x + 1, y + 1).
    struct BorderedCube
    {
        std::vector<std::vector<vec3>> levels; // empty below the first level
        uint32_t size = 0;                     // of level 0, without the border

        [[nodiscard]] uint32_t level_size(size_t level) const { return std::max<uint32_t>(1, size >> level); }
    };

    [[nodiscard]] BorderedCube add_borders(const FloatCube &cube, size_t first, platform::ThreadPool *pool);

    // Trilinear: sample_cube's bilinear read at `level`, lerped toward level + 1 by `fraction` when
    // it is above 0, per lane as sample_cube reads lanes.
    [[nodiscard]] Vec3Lanes sample_bordered(const BorderedCube &cube, size_t level, float fraction, const Vec3Lanes &d);

    // A frame per lane.
    struct FrameLanes
    {
        Vec3Lanes tangent, bitangent, normal;
    };

    // Adds sample_bordered(cube, level, fraction, l) * weight to `sum` per lane, where l is `d` in
    // the lane's frame: (tangent * d.x) + (bitangent * d.y) + (normal * d.z).
    void add_bordered(
        const BorderedCube &cube,
        size_t level,
        float fraction,
        const FrameLanes &frame,
        const vec3 &d,
        float weight,
        Vec3Lanes &sum
    );

    // Area-weighted box resampling: a destination texel averages the source texels it covers,
    // weighted by overlap. Upsampling replicates.
    void box_resample(
        const vec3 *src, uint32_t src_width, uint32_t src_height, vec3 *dst, uint32_t dst_width, uint32_t dst_height
    );

    // The image at max(1, floor(size / 2)) on each side, box-filtered. The pool runs rows, and null
    // runs them on the caller; the result does not depend on it.
    [[nodiscard]] Equirect halve(const Equirect &image, platform::ThreadPool *pool);

    // Level 0 of a `size` cube sampled from the equirectangular image.
    [[nodiscard]] FloatCube equirect_to_cube(const Equirect &image, uint32_t size, platform::ThreadPool *pool);

    // Adds box-filtered levels below level 0 down to 1 by 1, each max(1, floor(previous / 2)).
    // The pool runs rows, and null runs them on the caller; the result does not depend on it.
    void build_cube_mips(FloatCube &cube, platform::ThreadPool *pool);
} // namespace prep
