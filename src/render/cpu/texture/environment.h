#pragma once

// Environment lookups for the CPU shading and composite kernels, 8 lanes at a time: the bordered
// specular cube (ShadeEnvironment) with seamless bilinear and trilinear reads, the split-sum table,
// and the equirectangular background with a polynomial atan2.
// Needs: data/scene.h

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export
#include "src/render/cpu/texture/sample.h"   // IWYU pragma: export

namespace environment
{
    using simd::f32x8;
    using simd::i32x8;
    using simd::m32x8;

    // atan2(y, x) in [-pi, pi]. The ratio of the smaller to the larger magnitude, in [0, 1], goes
    // through Cephes atanf (Stephen L. Moshier, Cephes Math Library 2.2): a reduction by
    // tan(pi / 8) and a degree-9 odd polynomial, 1.9e-7 peak relative error. atan2(0, 0) is 0.
    inline f32x8 atan2(const f32x8 &y, const f32x8 &x) noexcept
    {
        constexpr float pi = std::numbers::pi_v<float>;
        const f32x8 ax = simd::abs(x);
        const f32x8 ay = simd::abs(y);
        const f32x8 most = simd::max(ax, ay);
        const f32x8 least = simd::min(ax, ay);
        const m32x8 nonzero = most > 0.0f;
        const f32x8 a = simd::select(nonzero, least / simd::select(nonzero, most, f32x8(1.0f)), f32x8(0.0f));
        // Above tan(pi / 8) the argument becomes (a - 1) / (a + 1) and pi / 4 is added back.
        const m32x8 reduced = a > 0.4142135623730950f;
        const f32x8 r = simd::select(reduced, (a - 1.0f) / (a + 1.0f), a);
        const f32x8 z = r * r;
        f32x8 p(8.05374449538e-2f);
        p = (p * z) - 1.38776856032e-1f;
        p = (p * z) + 1.99777106478e-1f;
        p = (p * z) - 3.33329491539e-1f;
        f32x8 angle = (p * z * r) + r;
        angle = simd::select(reduced, angle + (0.25f * pi), angle);
        angle = simd::select(ay > ax, (0.5f * pi) - angle, angle);
        angle = simd::select(x < 0.0f, pi - angle, angle);
        return simd::select(y < 0.0f, -angle, angle);
    }

    // prep::equirect_uv for a direction of any nonzero length: u from the azimuth, and v from the
    // polar angle written as atan2 of the horizontal length and y, which is acos(y / |d|) without
    // normalizing and without acos's loss of precision near the poles. u and v are within 2e-7
    // of the double results, under a thousandth of a texel of the widest background. The worst
    // found over four million random directions is 1.12e-7; tests/render/test_cpu_shading.cpp
    // checks the bound.
    inline void equirect_uv(const wide::real3 &d, f32x8 &u, f32x8 &v) noexcept
    {
        constexpr float inverse_pi = std::numbers::inv_pi_v<float>;
        u = 0.5f + (atan2(d.z, d.x) * (0.5f * inverse_pi));
        const f32x8 horizontal = simd::sqrt((d.x * d.x) + (d.z * d.z));
        v = atan2(horizontal, d.y) * inverse_pi;
    }

    // Texel `index` of RGBA16F texels read as 4-byte words: R and G in the first word, B in the
    // low half of the second.
    inline wide::real3 half_rgb_at(const int32_t *words, const i32x8 &index) noexcept
    {
        const simd::Pair<i32x8> texel = simd::gather_pair(words, index * 2);
        return { texture::half_to_float(texel.first), texture::half_to_float(texel.first >> 16),
                 texture::half_to_float(texel.second) };
    }

    // Texels `index` and `index + 1` of a float RGB array: their six floats in three paired reads.
    inline simd::Pair<wide::real3> rgb_pair_at(const float *texels, const i32x8 &index) noexcept
    {
        const i32x8 first = index * 3;
        const simd::Pair<f32x8> rg = simd::gather_pair(texels, first);
        const simd::Pair<f32x8> br = simd::gather_pair(texels, first + 2);
        const simd::Pair<f32x8> gb = simd::gather_pair(texels, first + 4);
        return { { rg.first, rg.second, br.first }, { br.second, gb.first, gb.second } };
    }

    // prep::sample_equirect: bilinear, wrapping in u and clamping in v.
    inline wide::real3 sample_equirect(const ShadeEnvironment &env, const f32x8 &u, const f32x8 &v) noexcept
    {
        const f32x8 width(static_cast<float>(env.equirect_width));
        const f32x8 height(static_cast<float>(env.equirect_height));
        const f32x8 x = (u * width) - 0.5f;
        const f32x8 y = (v * height) - 0.5f;
        const f32x8 x_floor = simd::floor(x);
        const f32x8 y_floor = simd::floor(y);
        const f32x8 fx = x - x_floor;
        const f32x8 fy = y - y_floor;
        const f32x8 last_x = width - 1.0f;
        const f32x8 last_y = height - 1.0f;
        // u in [0, 1] puts the floor in [-1, width - 1]; the clamps hold NaN and rounding in range.
        const f32x8 x0 = simd::select(x_floor < 0.0f, x_floor + width, x_floor);
        const f32x8 x1 = simd::select(x_floor + 1.0f > last_x, x_floor + 1.0f - width, x_floor + 1.0f);
        const i32x8 c0 = simd::trunc_to_i32(simd::min(simd::max(x0, 0.0f), last_x));
        const i32x8 c1 = simd::trunc_to_i32(simd::min(simd::max(x1, 0.0f), last_x));
        const i32x8 row = i32x8(env.equirect_width);
        const i32x8 r0 = simd::trunc_to_i32(simd::min(simd::max(y_floor, 0.0f), last_y)) * row;
        const i32x8 r1 = simd::trunc_to_i32(simd::min(simd::max(y_floor + 1.0f, 0.0f), last_y)) * row;
        const wide::real3 top = wide::lerp(half_rgb_at(env.equirect, r0 + c0), half_rgb_at(env.equirect, r0 + c1), fx);
        const wide::real3 bottom =
            wide::lerp(half_rgb_at(env.equirect, r1 + c0), half_rgb_at(env.equirect, r1 + c1), fx);
        return wide::lerp(top, bottom, fy);
    }

    // The Vulkan face selection of prep::cube_coord: the face, and s and t in [0, 1] on it.
    struct CubeCoord
    {
        i32x8 face;
        f32x8 s, t;
    };

    inline CubeCoord cube_coord(const wide::real3 &d) noexcept
    {
        const f32x8 ax = simd::abs(d.x);
        const f32x8 ay = simd::abs(d.y);
        const f32x8 az = simd::abs(d.z);
        const m32x8 x_major = (ax >= ay) & (ax >= az);
        const m32x8 y_major = ~x_major & (ay >= az);
        const m32x8 px = d.x >= 0.0f;
        const m32x8 py = d.y >= 0.0f;
        const m32x8 pz = d.z >= 0.0f;
        CubeCoord c;
        c.face = simd::select(
            x_major, simd::select(px, i32x8(0), i32x8(1)),
            simd::select(y_major, simd::select(py, i32x8(2), i32x8(3)), simd::select(pz, i32x8(4), i32x8(5)))
        );
        const f32x8 sc =
            simd::select(x_major, simd::select(px, -d.z, d.z), simd::select(y_major, d.x, simd::select(pz, d.x, -d.x)));
        const f32x8 tc = simd::select(y_major, simd::select(py, d.z, -d.z), -d.y);
        const f32x8 ma = simd::select(x_major, ax, simd::select(y_major, ay, az));
        const m32x8 positive = ma > 0.0f;
        const f32x8 half_reciprocal = simd::select(positive, 0.5f / simd::select(positive, ma, f32x8(1.0f)), 0.0f);
        c.s = (sc * half_reciprocal) + 0.5f;
        c.t = (tc * half_reciprocal) + 0.5f;
        return c;
    }

    // Bilinear within one bordered level per lane, prep::sample_bordered's read.
    inline wide::real3 cube_level(const ShadeEnvironment &env, const CubeCoord &c, const i32x8 &level) noexcept
    {
        const i32x8 size_i = simd::gather(env.cube_size, level);
        const f32x8 size = simd::to_f32(size_i);
        const i32x8 first = simd::gather(env.cube_first, level);
        const f32x8 x = (c.s * size) - 0.5f;
        const f32x8 y = (c.t * size) - 0.5f;
        const f32x8 x_floor = simd::floor(x);
        const f32x8 y_floor = simd::floor(y);
        const f32x8 fx = x - x_floor;
        const f32x8 fy = y - y_floor;
        // s and t in [0, 1] keep the floors in [-1, size - 1]; the clamp keeps reads in the face.
        const f32x8 last = size - 1.0f;
        const i32x8 x0 = simd::trunc_to_i32(simd::min(simd::max(x_floor, -1.0f), last)) + 1;
        const i32x8 y0 = simd::trunc_to_i32(simd::min(simd::max(y_floor, -1.0f), last)) + 1;
        const i32x8 stride = size_i + 2;
        const i32x8 at = first + (((c.face * stride) + y0) * stride) + x0;
        const simd::Pair<wide::real3> upper = rgb_pair_at(env.cube, at);
        const simd::Pair<wide::real3> lower = rgb_pair_at(env.cube, at + stride);
        const wide::real3 top = wide::lerp(upper.first, upper.second, fx);
        const wide::real3 bottom = wide::lerp(lower.first, lower.second, fx);
        return wide::lerp(top, bottom, fy);
    }

    // Trilinear between the two levels around `lod`, clamped to the cube's levels.
    inline wide::real3 sample_cube(const ShadeEnvironment &env, const wide::real3 &d, const f32x8 &lod) noexcept
    {
        const CubeCoord c = cube_coord(d);
        const auto last = static_cast<float>(env.cube_levels - 1);
        const f32x8 clamped = simd::min(simd::max(lod, 0.0f), f32x8(last));
        const f32x8 hi = simd::floor(clamped);
        const i32x8 fine = simd::trunc_to_i32(hi);
        const f32x8 fraction = clamped - hi;
        const wide::real3 value = cube_level(env, c, fine);
        const m32x8 blend = fraction > 0.0f;
        if (!simd::any(blend))
        {
            return value;
        }
        const i32x8 coarse = simd::min(fine + 1, i32x8(env.cube_levels - 1));
        return wide::select(blend, wide::lerp(value, cube_level(env, c, coarse), fraction), value);
    }

    // The split-sum table's (scale, bias) at (n_dot_v, roughness), bilinear with texel centers at
    // (i + 0.5) / size and clamped at the edges.
    inline void brdf_lookup(
        const float *table, int32_t size, const f32x8 &n_dot_v, const f32x8 &roughness, f32x8 &scale, f32x8 &bias
    ) noexcept
    {
        const f32x8 n(static_cast<float>(size));
        const f32x8 last = n - 1.0f;
        const f32x8 x = (n_dot_v * n) - 0.5f;
        const f32x8 y = (roughness * n) - 0.5f;
        const f32x8 x_floor = simd::floor(x);
        const f32x8 y_floor = simd::floor(y);
        const f32x8 fx = x - x_floor;
        const f32x8 fy = y - y_floor;
        const i32x8 x0 = simd::trunc_to_i32(simd::min(simd::max(x_floor, 0.0f), last));
        const i32x8 x1 = simd::trunc_to_i32(simd::min(simd::max(x_floor + 1.0f, 0.0f), last));
        const i32x8 row = i32x8(size);
        const i32x8 y0 = simd::trunc_to_i32(simd::min(simd::max(y_floor, 0.0f), last)) * row;
        const i32x8 y1 = simd::trunc_to_i32(simd::min(simd::max(y_floor + 1.0f, 0.0f), last)) * row;
        const simd::Pair<f32x8> t00 = simd::gather_pair(table, (y0 + x0) * 2);
        const simd::Pair<f32x8> t10 = simd::gather_pair(table, (y0 + x1) * 2);
        const simd::Pair<f32x8> t01 = simd::gather_pair(table, (y1 + x0) * 2);
        const simd::Pair<f32x8> t11 = simd::gather_pair(table, (y1 + x1) * 2);
        scale = wide::lerp(wide::lerp(t00.first, t10.first, fx), wide::lerp(t01.first, t11.first, fx), fy);
        bias = wide::lerp(wide::lerp(t00.second, t10.second, fx), wide::lerp(t01.second, t11.second, fx), fy);
    }
} // namespace environment
