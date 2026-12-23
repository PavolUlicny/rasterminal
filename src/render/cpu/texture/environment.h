#if defined(RT_TEXTURE_ENVIRONMENT_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TEXTURE_ENVIRONMENT_H
#undef RT_TEXTURE_ENVIRONMENT_H
#else
#define RT_TEXTURE_ENVIRONMENT_H
#endif

// Environment lookups for the CPU shading and composite kernels, LANES at a time: the bordered
// specular cube (ShadeEnvironment) with seamless bilinear and trilinear reads, the split-sum table,
// and the equirectangular background with a polynomial atan2.
// Needs: data/scene.h

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export
#include "src/render/cpu/texture/half.h"     // IWYU pragma: export

namespace environment
{
    using simd::f32v;
    using simd::i32v;
    using simd::m32v;

    // `d` through a row-major rotation.
    inline wide::real3 rotate(const float rows[3][3], const wide::real3 &d) noexcept
    {
        return { (d.x * rows[0][0]) + (d.y * rows[0][1]) + (d.z * rows[0][2]),
                 (d.x * rows[1][0]) + (d.y * rows[1][1]) + (d.z * rows[1][2]),
                 (d.x * rows[2][0]) + (d.y * rows[2][1]) + (d.z * rows[2][2]) };
    }

    // ShadeEnvironment::sh or ambient as the shared math takes it.
    inline wide::Sh9 sh9(const float (&coefficients)[9][3]) noexcept
    {
        using wide::broadcast;
        return { broadcast(coefficients[0]), broadcast(coefficients[1]), broadcast(coefficients[2]),
                 broadcast(coefficients[3]), broadcast(coefficients[4]), broadcast(coefficients[5]),
                 broadcast(coefficients[6]), broadcast(coefficients[7]), broadcast(coefficients[8]) };
    }

    // atan2(y, x) in [-pi, pi]. The ratio of the smaller to the larger magnitude, in [0, 1], goes
    // through Cephes atanf (Stephen L. Moshier, Cephes Math Library 2.2): a reduction by
    // tan(pi / 8) and a degree-9 odd polynomial, 1.9e-7 peak relative error. atan2(0, 0) is 0.
    inline f32v atan2(const f32v &y, const f32v &x) noexcept
    {
        constexpr float pi = std::numbers::pi_v<float>;
        const f32v ax = simd::abs(x);
        const f32v ay = simd::abs(y);
        const f32v most = simd::max(ax, ay);
        const f32v least = simd::min(ax, ay);
        const m32v nonzero = most > 0.0f;
        const f32v a = simd::select(nonzero, least / simd::select(nonzero, most, f32v(1.0f)), f32v(0.0f));
        // Above tan(pi / 8) the argument becomes (a - 1) / (a + 1) and pi / 4 is added back.
        const m32v reduced = a > 0.4142135623730950f;
        const f32v r = simd::select(reduced, (a - 1.0f) / (a + 1.0f), a);
        const f32v z = r * r;
        f32v p(8.05374449538e-2f);
        p = (p * z) - 1.38776856032e-1f;
        p = (p * z) + 1.99777106478e-1f;
        p = (p * z) - 3.33329491539e-1f;
        f32v angle = (p * z * r) + r;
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
    inline void equirect_uv(const wide::real3 &d, f32v &u, f32v &v) noexcept
    {
        constexpr float inverse_pi = std::numbers::inv_pi_v<float>;
        u = 0.5f + (atan2(d.z, d.x) * (0.5f * inverse_pi));
        const f32v horizontal = simd::sqrt((d.x * d.x) + (d.z * d.z));
        v = atan2(horizontal, d.y) * inverse_pi;
    }

    // Texel `index` of RGBA16F texels read as 4-byte words, of two channels each.
    inline wide::real3 half_rgb_at(const int32_t *words, const i32v &index) noexcept
    {
        const simd::Pair<i32v> texel = simd::gather_pair(words, index * 2);
        const simd::Pair<i32v> rg = simd::unpack16(texel.first);
        return { texture::half_to_float(rg.first), texture::half_to_float(rg.second),
                 texture::half_to_float(simd::unpack16(texel.second).first) };
    }

    // prep::sample_equirect: bilinear, wrapping in u and clamping in v.
    inline wide::real3 sample_equirect(const ShadeEnvironment &env, const f32v &u, const f32v &v) noexcept
    {
        const f32v width(static_cast<float>(env.equirect_width));
        const f32v height(static_cast<float>(env.equirect_height));
        const f32v x = (u * width) - 0.5f;
        const f32v y = (v * height) - 0.5f;
        const f32v x_floor = simd::floor(x);
        const f32v y_floor = simd::floor(y);
        const f32v fx = x - x_floor;
        const f32v fy = y - y_floor;
        const f32v last_x = width - 1.0f;
        const f32v last_y = height - 1.0f;
        // u in [0, 1] puts the floor in [-1, width - 1]; the clamps hold NaN and rounding in range.
        const f32v x0 = simd::select(x_floor < 0.0f, x_floor + width, x_floor);
        const f32v x1 = simd::select(x_floor + 1.0f > last_x, x_floor + 1.0f - width, x_floor + 1.0f);
        const i32v c0 = simd::trunc_to_i32(simd::min(simd::max(x0, 0.0f), last_x));
        const i32v c1 = simd::trunc_to_i32(simd::min(simd::max(x1, 0.0f), last_x));
        const i32v row = i32v(env.equirect_width);
        const i32v r0 = simd::trunc_to_i32(simd::min(simd::max(y_floor, 0.0f), last_y)) * row;
        const i32v r1 = simd::trunc_to_i32(simd::min(simd::max(y_floor + 1.0f, 0.0f), last_y)) * row;
        const wide::real3 top = wide::lerp(half_rgb_at(env.equirect, r0 + c0), half_rgb_at(env.equirect, r0 + c1), fx);
        const wide::real3 bottom =
            wide::lerp(half_rgb_at(env.equirect, r1 + c0), half_rgb_at(env.equirect, r1 + c1), fx);
        return wide::lerp(top, bottom, fy);
    }

    // The Vulkan face selection of prep::cube_coord: the face, and s and t in [0, 1] on it.
    struct CubeCoord
    {
        i32v face;
        f32v s, t;
    };

    inline CubeCoord cube_coord(const wide::real3 &d) noexcept
    {
        const f32v ax = simd::abs(d.x);
        const f32v ay = simd::abs(d.y);
        const f32v az = simd::abs(d.z);
        const m32v x_major = (ax >= ay) & (ax >= az);
        const m32v y_major = ~x_major & (ay >= az);
        const m32v px = d.x >= 0.0f;
        const m32v py = d.y >= 0.0f;
        const m32v pz = d.z >= 0.0f;
        CubeCoord c;
        c.face = simd::select(
            x_major, simd::select(px, i32v(0), i32v(1)),
            simd::select(y_major, simd::select(py, i32v(2), i32v(3)), simd::select(pz, i32v(4), i32v(5)))
        );
        const f32v sc =
            simd::select(x_major, simd::select(px, -d.z, d.z), simd::select(y_major, d.x, simd::select(pz, d.x, -d.x)));
        const f32v tc = simd::select(y_major, simd::select(py, d.z, -d.z), -d.y);
        const f32v ma = simd::select(x_major, ax, simd::select(y_major, ay, az));
        const m32v positive = ma > 0.0f;
        const f32v half_reciprocal = simd::select(positive, 0.5f / simd::select(positive, ma, f32v(1.0f)), 0.0f);
        c.s = (sc * half_reciprocal) + 0.5f;
        c.t = (tc * half_reciprocal) + 0.5f;
        return c;
    }

    // The rows of texel pairs a trilinear read of the cube sums, `count` per lane: two of the finer level
    // and then two of the coarser one.
    struct CubeRows
    {
        alignas(simd::LANE_ALIGN) int32_t at[4][simd::LANES]; // in the cube's floats
        simd::TripleWeights weights[4];
        int count;
    };

    // Appends the rows of prep::sample_bordered's bilinear read within one bordered level per lane.
    SIMD_INLINE void add_level(
        const ShadeEnvironment &env, const CubeCoord &c, const i32v &level, const f32v &weight, CubeRows &rows
    ) noexcept
    {
        const i32v size_i = simd::gather(env.cube_size, level);
        const f32v size = simd::to_f32(size_i);
        const f32v x = (c.s * size) - 0.5f;
        const f32v y = (c.t * size) - 0.5f;
        const f32v x_floor = simd::floor(x);
        const f32v y_floor = simd::floor(y);
        // s and t in [0, 1] keep the floors in [-1, size - 1]; the clamp keeps reads in the face.
        const f32v last = size - 1.0f;
        const i32v x0 = simd::trunc_to_i32(simd::min(simd::max(x_floor, -1.0f), last)) + 1;
        const i32v y0 = simd::trunc_to_i32(simd::min(simd::max(y_floor, -1.0f), last)) + 1;
        const i32v stride = size_i + 2;
        const i32v at = simd::gather(env.cube_first, level) + (((c.face * stride) + y0) * stride) + x0;
        const f32v lower = weight * (y - y_floor);
        const auto add = [&](const i32v &texel, const f32v &share) SIMD_LAMBDA
        {
            const f32v right = share * (x - x_floor);
            simd::store(rows.at[rows.count], texel * 3);
            simd::store(rows.weights[rows.count].left, share - right);
            simd::store(rows.weights[rows.count].right, right);
            ++rows.count;
        };
        add(at, weight - lower);
        add(at + stride, lower);
    }

    // Trilinear between the two levels around `lod`, clamped to the cube's levels. Inlined wherever it is
    // read, or a second caller would turn it into a call that slows every surface.
    SIMD_INLINE wide::real3 sample_cube(const ShadeEnvironment &env, const wide::real3 &d, const f32v &lod) noexcept
    {
        const CubeCoord c = cube_coord(d);
        const auto last = static_cast<float>(env.cube_levels - 1);
        const f32v clamped = simd::min(simd::max(lod, 0.0f), f32v(last));
        const f32v hi = simd::floor(clamped);
        const i32v fine = simd::trunc_to_i32(hi);
        const f32v fraction = clamped - hi;
        CubeRows rows; // NOLINT(cppcoreguidelines-pro-type-member-init): add_level fills what is read
        rows.count = 0;
        add_level(env, c, fine, 1.0f - fraction, rows);
        if (simd::any(fraction > 0.0f))
        {
            add_level(env, c, simd::min(fine + 1, i32v(env.cube_levels - 1)), fraction, rows);
        }
        f32v rgb[3];
        simd::sum_triples(
            [&](int n, int l) SIMD_LAMBDA { return env.cube + rows.at[n][l]; }, rows.weights, rows.count, rgb
        );
        return { rgb[0], rgb[1], rgb[2] };
    }

    // The split-sum table's (scale, bias) at (n_dot_v, roughness), bilinear with texel centers at
    // (i + 0.5) / size and clamped at the edges. `size` is at least 2.
    SIMD_INLINE void brdf_lookup(
        const float *table, int32_t size, const f32v &n_dot_v, const f32v &roughness, f32v &scale, f32v &bias
    ) noexcept
    {
        const f32v n(static_cast<float>(size));
        const f32v x = simd::min(simd::max((n_dot_v * n) - 0.5f, 0.0f), n - 1.0f);
        const f32v y = simd::min(simd::max((roughness * n) - 0.5f, 0.0f), n - 1.0f);
        // Both texels of a row and both rows stay in the table.
        const f32v x0 = simd::min(simd::floor(x), n - 2.0f);
        const f32v y0 = simd::min(simd::floor(y), n - 2.0f);
        const f32v fx = x - x0;
        const f32v fy = y - y0;
        alignas(simd::LANE_ALIGN) int32_t at[simd::LANES];
        simd::store(at, ((simd::trunc_to_i32(y0) * size) + simd::trunc_to_i32(x0)) * 2);
        f32v upper[4];
        f32v lower[4];
        simd::load_rows4([&](int l) SIMD_LAMBDA { return table + at[l]; }, upper);
        simd::load_rows4([&](int l) SIMD_LAMBDA { return table + at[l] + (ptrdiff_t{ size } * 2); }, lower);
        scale = wide::lerp(wide::lerp(upper[0], upper[2], fx), wide::lerp(lower[0], lower[2], fx), fy);
        bias = wide::lerp(wide::lerp(upper[1], upper[3], fx), wide::lerp(lower[1], lower[3], fx), fy);
    }
} // namespace environment

#endif
