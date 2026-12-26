#if defined(RT_SHADE_SHADOW_LOOKUP_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_SHADOW_LOOKUP_H
#undef RT_SHADE_SHADOW_LOOKUP_H
#else
#define RT_SHADE_SHADOW_LOOKUP_H
#endif

// The filtered lookup of a shadow map, LANES receivers at a time.
// Needs: data/frame.h, data/scene.h, data/tile.h, src/frame/frame_desc.h, <array>

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export

namespace shadow_lookup
{
    using simd::f32v;
    using simd::i32v;
    using simd::m32v;
    using wide::broadcast;
    using wide::real3;

    // A shadow map face's matrix rows (ShadeShadowMap) in the lanes.
    struct FaceRows
    {
        f32v m[4][4];
    };

    // The map's first face in every lane.
    inline FaceRows face_rows(const ShadeShadowMap &map) noexcept
    {
        FaceRows out;
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                out.m[r][c] = f32v(map.matrix[(4 * r) + c]);
            }
        }
        return out;
    }

    // Each lane's own face of a cube map.
    inline FaceRows face_rows(const ShadeShadowMap &map, const i32v &face) noexcept
    {
        FaceRows out;
        const i32v first = face * 16;
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                out.m[r][c] = simd::gather(map.matrix, first + static_cast<int32_t>((4 * r) + c));
            }
        }
        return out;
    }

    inline f32v clip_row(const FaceRows &rows, size_t r, const real3 &q) noexcept
    {
        return (rows.m[r][0] * q.x) + (rows.m[r][1] * q.y) + (rows.m[r][2] * q.z) + rows.m[r][3];
    }

    // The cube face, in +X -X +Y -Y +Z -Z order, of the direction `d` from the light: the
    // axis of the largest magnitude, x before y before z on ties, and its sign, + for 0.
    inline i32v cube_face(const real3 &d) noexcept
    {
        const f32v ax = simd::abs(d.x);
        const f32v ay = simd::abs(d.y);
        const f32v az = simd::abs(d.z);
        const m32v x_major = (ax >= ay) & (ax >= az);
        const m32v y_major = ~x_major & (ay >= az);
        const f32v major = simd::select(x_major, d.x, simd::select(y_major, d.y, d.z));
        const i32v axis = simd::select(x_major, i32v(0), simd::select(y_major, i32v(2), i32v(4)));
        return axis + simd::select(major >= 0.0f, i32v(0), i32v(1));
    }

    // Reverse-Z depth of anchor-relative `q` under `rows`, clamped to [0, 1].
    inline f32v map_depth(const FaceRows &rows, const real3 &q, bool orthographic) noexcept
    {
        const f32v z = clip_row(rows, 2, q);
        return wide::saturate(orthographic ? z : z / clip_row(rows, 3, q));
    }

    // The filtered visibility of `map` at the lanes' receivers: `p` camera-relative, `n` the
    // unit normal before normal mapping, `n_dot_l` its dot product with the unit direction
    // toward the light, `lifted` their ShadeInstance::lifted, null for all 0. Every lane reads its 4x4 footprint by
    // gathers; texels outside the map read the cleared depth 0, which compares lit.
    inline f32v shadow_visibility(
        const FrameInputs &f,
        const ShadeShadowMap &map,
        const real3 &p,
        const real3 &n,
        const f32v &n_dot_l,
        const f32v *lifted
    ) noexcept
    {
        const bool orthographic = map.kind == frame::ShadowMapKind::Orthographic;
        const bool cube = map.kind == frame::ShadowMapKind::Cube;
        const real3 q = p + broadcast(f.lights.eye_from_anchor);
        const real3 light = broadcast(map.light_anchor);
        FaceRows rows = cube ? face_rows(map, cube_face(q - light)) : face_rows(map);
        const f32v texel_world = orthographic ? f32v(map.texel) : clip_row(rows, 3, q) * map.texel;
        const real3 shifted = q + (n * wide::shadow_normal_offset(texel_world));
        i32v face(0);
        if (cube)
        {
            face = cube_face(shifted - light);
            rows = face_rows(map, face);
        }
        const real3 away = orthographic ? broadcast(map.travel) : wide::normalize(shifted - light);
        const f32v w = orthographic ? f32v(1.0f) : clip_row(rows, 3, shifted);
        const f32v size(static_cast<float>(map.size));
        const f32v u = (((clip_row(rows, 0, shifted) / w) * 0.5f) + 0.5f) * size;
        const f32v v = (0.5f - ((clip_row(rows, 1, shifted) / w) * 0.5f)) * size;
        const f32v z = wide::saturate(clip_row(rows, 2, shifted) / w);
        const f32v texel_depth = simd::abs(z - map_depth(rows, shifted + (away * texel_world), orthographic));
        f32v receiver = z + wide::shadow_depth_bias(n_dot_l, texel_depth);
        if (lifted != nullptr)
        {
            receiver = receiver + simd::select(*lifted > 0.0f, map.lift / w, f32v(0.0f));
        }

        // The footprint's first texel and the fractions, from coordinates held a few texels
        // outside the map, where every texel is outside and the fractions do not matter, so
        // that they convert to int32.
        const f32v limit = size + 4.0f;
        const f32v cu = simd::min(simd::max(u - 0.5f, f32v(-4.0f)), limit);
        const f32v cv = simd::min(simd::max(v - 0.5f, f32v(-4.0f)), limit);
        const f32v floor_u = simd::floor(cu);
        const f32v floor_v = simd::floor(cv);
        const f32v fx = cu - floor_u;
        const f32v fy = cv - floor_v;
        const i32v bx = simd::trunc_to_i32(floor_u) - 1;
        const i32v by = simd::trunc_to_i32(floor_v) - 1;
        const int32_t texels = map.size;
        const int32_t tile_row = (map.size / static_cast<int32_t>(TILE_SIZE)) * static_cast<int32_t>(TILE_PIXELS);
        const i32v face_first = face * (texels * texels);
        std::array<i32v, 4> column{};
        std::array<m32v, 4> inside_x{};
        for (size_t i = 0; i < 4; ++i)
        {
            const i32v x = bx + static_cast<int32_t>(i);
            inside_x.at(i) = (x >= 0) & (x < texels);
            const i32v held = simd::min(simd::max(x, i32v(0)), i32v(texels - 1));
            column.at(i) = ((held >> 5) * static_cast<int32_t>(TILE_PIXELS)) + (held & 31);
        }
        static_assert(TILE_SIZE == 32);
        std::array<f32v, 4> rows_lit{};
        m32v all_lit = i32v(0) == i32v(0);
        for (size_t j = 0; j < 4; ++j)
        {
            const i32v y = by + static_cast<int32_t>(j);
            const m32v inside_y = (y >= 0) & (y < texels);
            const i32v held = simd::min(simd::max(y, i32v(0)), i32v(texels - 1));
            const i32v row = face_first + ((held >> 5) * tile_row) + ((held & 31) * 32);
            std::array<f32v, 4> lit{};
            for (size_t i = 0; i < 4; ++i)
            {
                const f32v texel =
                    simd::select(inside_x.at(i) & inside_y, simd::gather(map.depth, row + column.at(i)), f32v(0.0f));
                const m32v passes = receiver >= texel;
                all_lit = all_lit & passes;
                lit.at(i) = simd::select(passes, f32v(1.0f), f32v(0.0f));
            }
            rows_lit.at(j) = wide::shadow_row(lit[0], lit[1], lit[2], lit[3], fx);
        }
        // A footprint that passes everywhere is exactly lit, as without the map; the filter's
        // sum of fractions can round a last bit away from 1.
        return simd::select(
            all_lit, f32v(1.0f), wide::shadow_filter(rows_lit[0], rows_lit[1], rows_lit[2], rows_lit[3], fy)
        );
    }
} // namespace shadow_lookup

#endif
