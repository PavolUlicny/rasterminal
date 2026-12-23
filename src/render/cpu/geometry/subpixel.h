#if defined(RT_GEOMETRY_SUBPIXEL_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_GEOMETRY_SUBPIXEL_H
#undef RT_GEOMETRY_SUBPIXEL_H
#else
#define RT_GEOMETRY_SUBPIXEL_H
#endif

// Vertices on the 1/256 pixel grid, for the front end, which snaps triangles, and for the passes
// that rebuild points and segments.
// Needs: data/triangles.h, <cmath>, <cstdint>

#include "src/render/cpu/simd/simd.h" // IWYU pragma: export

namespace subpixel
{
    using simd::f32v;
    using simd::i32v;

    // A clamp that holds snapped coordinates below 2^23 whatever the clip arithmetic rounds to.
    // Inside the guard band (front_end.cpp) they stay within (16384 + 8192) * 256 anyway.
    inline constexpr float SNAP_LIMIT_PIXELS = 32767.0f;

    // Pixels to 1/256 pixel, rounding ties to even. A NaN clamps to the upper limit.
    inline int32_t snap(float pixels) noexcept
    {
        float v = pixels < SNAP_LIMIT_PIXELS ? pixels : SNAP_LIMIT_PIXELS;
        v = v > -SNAP_LIMIT_PIXELS ? v : -SNAP_LIMIT_PIXELS;
        v *= static_cast<float>(SUBPIXEL_ONE);
        // |v| < 2^23, so the sum has no bits left for a fraction and rounds as round_to_i32 does.
        const float shift = std::copysign(0x1p23f, v);
        return static_cast<int32_t>((v + shift) - shift);
    }
    inline i32v snap(const f32v &pixels) noexcept
    {
        return simd::round_to_i32(
            simd::max(simd::min(pixels, SNAP_LIMIT_PIXELS), -SNAP_LIMIT_PIXELS) * static_cast<float>(SUBPIXEL_ONE)
        );
    }

    // Division by SUBPIXEL_ONE rounding toward negative infinity: C++20 shifts signed values
    // arithmetically.
    template <class T> T floor_div(T value) noexcept
    {
        static_assert(SUBPIXEL_ONE == 256);
        return value >> 8; // NOLINT(hicpp-signed-bitwise)
    }

    // The first pixel whose center is at or right of `snapped`, and the last at or left of it.
    inline int32_t first_center(int32_t snapped) noexcept
    {
        return floor_div(snapped - SUBPIXEL_HALF + SUBPIXEL_ONE - 1);
    }
    inline int32_t last_center(int32_t snapped) noexcept
    {
        return floor_div(snapped - SUBPIXEL_HALF);
    }
    inline i32v first_center(const i32v &snapped) noexcept
    {
        return (snapped + i32v(SUBPIXEL_ONE - 1 - SUBPIXEL_HALF)) >> 8;
    }
    inline i32v last_center(const i32v &snapped) noexcept
    {
        return (snapped - i32v(SUBPIXEL_HALF)) >> 8;
    }

    // How far the center of pixel index `pixel` is from the snapped `origin` along one axis, in
    // pixels. Pixel indices stay below 2^14 and snapped coordinates within 2^23, so the difference
    // in 1/256 pixel is an integer below 2^24 and converts to float exactly.
    inline float from_origin(int32_t pixel, int32_t origin) noexcept
    {
        return static_cast<float>((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
               (1.0f / static_cast<float>(SUBPIXEL_ONE));
    }
    inline f32v from_origin(const i32v &pixel, const i32v &origin) noexcept
    {
        return simd::to_f32((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
               (1.0f / static_cast<float>(SUBPIXEL_ONE));
    }
} // namespace subpixel

#endif
