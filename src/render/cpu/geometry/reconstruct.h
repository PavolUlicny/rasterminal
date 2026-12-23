#if defined(RT_GEOMETRY_RECONSTRUCT_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_GEOMETRY_RECONSTRUCT_H
#undef RT_GEOMETRY_RECONSTRUCT_H
#else
#define RT_GEOMETRY_RECONSTRUCT_H
#endif

// The pixel reconstruction that the masked raster, shading and the AO normal prepass run, so a
// masked pixel's opacity reads the barycentrics, derivatives and texels shading would, and AO the
// normals shading has: a triangle of a draw-instance from its clip-space vertices, material slots
// sampled through it, and the material's resolved opacity. Points and segments too, which the
// raster covers and the other passes rebuild in the same arithmetic.
// Needs: data/frame.h, data/materials.h, data/scene.h, data/tile.h, data/triangles.h,
// Needs: src/math/linalg.h, src/prep/material.h, src/prep/prepared_scene.h,
// Needs: <algorithm>, <iterator>, <utility>

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export
#include "src/render/cpu/texture/sample.h"   // IWYU pragma: export

namespace reconstruct
{
    using simd::f32v;
    using simd::i32v;
    using simd::LANE_ALIGN;
    using simd::LANES;

    inline void cross3(const float a[3], const float b[3], float out[3]) noexcept
    {
        out[0] = (a[1] * b[2]) - (a[2] * b[1]);
        out[1] = (a[2] * b[0]) - (a[0] * b[2]);
        out[2] = (a[0] * b[1]) - (a[1] * b[0]);
    }

    inline float dot3(const float a[3], const float b[3]) noexcept
    {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    }

    inline float affine(const float row[4], const vec3 &p) noexcept
    {
        return (row[0] * p.x) + (row[1] * p.y) + (row[2] * p.z) + row[3];
    }

    // The homogeneous edge functions of the triangle's clip-space (x, y, w) vertices, `index` its
    // three vertex indices: E_k(x, y) = edge[k] . (x, y, 1) at NDC (x, y), and the
    // perspective-correct barycentric of vertex k is E_k / (E_0 + E_1 + E_2), behind the eye too.
    // Returns 1 when the triangle winds counterclockwise in NDC and -1 otherwise: the sign of the
    // determinant of those vertices.
    inline float clip_edges(const ShadeInstance &in, const uint32_t *index, float edge[3][3]) noexcept
    {
        float clip[3][3];
        for (size_t k = 0; k < 3; ++k)
        {
            const vec3 &p = in.positions[index[k]];
            clip[k][0] = affine(in.clip_rows[0], p);
            clip[k][1] = affine(in.clip_rows[1], p);
            clip[k][2] = affine(in.clip_rows[3], p);
        }
        for (size_t k = 0; k < 3; ++k)
        {
            cross3(clip[(k + 1) % 3], clip[(k + 2) % 3], edge[k]);
        }
        return dot3(edge[0], clip[0]) < 0.0f ? -1.0f : 1.0f;
    }

    // The triangle's camera-relative world `position`s, its edge functions (clip_edges) and its
    // normals turned toward the viewer's side: the `geometric` cross product of its edges, and
    // per vertex the vertex normal through the cofactor rows, or the geometric normal when the
    // primitive has none. Neither is normalized. Returns clip_edges' sign.
    inline float facing_normals(
        const ShadeInstance &in,
        const uint32_t *index,
        float edge[3][3],
        float position[3][3],
        float normal[3][3],
        float geometric[3]
    ) noexcept
    {
        for (size_t k = 0; k < 3; ++k)
        {
            const vec3 &p = in.positions[index[k]];
            for (size_t r = 0; r < 3; ++r)
            {
                position[k][r] = affine(in.rows[r], p);
            }
        }
        // The determinant's sign is positive when the triangle winds counterclockwise in NDC,
        // that is when its geometric normal (the camera-relative cross product, which the
        // cofactor normals agree with) faces the eye, for vertices behind the eye too.
        // Mirrored instances need no extra flip: their cofactor already turns the normals
        // along with the winding.
        const float sign = clip_edges(in, index, edge);
        float e1[3];
        float e2[3];
        for (size_t r = 0; r < 3; ++r)
        {
            e1[r] = position[1][r] - position[0][r];
            e2[r] = position[2][r] - position[0][r];
        }
        cross3(e1, e2, geometric);
        geometric[0] *= sign;
        geometric[1] *= sign;
        geometric[2] *= sign;
        for (size_t k = 0; k < 3; ++k)
        {
            if (in.normals == nullptr)
            {
                for (size_t r = 0; r < 3; ++r)
                {
                    normal[k][r] = geometric[r];
                }
                continue;
            }
            const vec3 &n = in.normals[index[k]];
            for (size_t r = 0; r < 3; ++r)
            {
                const float *row = in.normal_rows[r];
                normal[k][r] = sign * ((row[0] * n.x) + (row[1] * n.y) + (row[2] * n.z));
            }
        }
        return sign;
    }

    // NDC x of the centers of pixel columns `x`, and NDC y of the center of row `y`, from
    // ViewPart::ndc_x and ndc_y.
    inline f32v center_x(const i32v &x, float ndc_x) noexcept
    {
        return ((simd::to_f32(x) + 0.5f) * ndc_x) - 1.0f;
    }

    inline float center_y(uint32_t y, float ndc_y) noexcept
    {
        return 1.0f - ((static_cast<float>(y) + 0.5f) * ndc_y);
    }

    // Perspective-correct barycentrics at the pixel centers and their derivatives per pixel step.
    struct Barycentrics
    {
        f32v b[3];
        f32v dx[3];
        f32v dy[3];

        [[nodiscard]] f32v at(const f32v (&v)[3]) const noexcept
        {
            return (b[0] * v[0]) + (b[1] * v[1]) + (b[2] * v[2]);
        }
    };

    // From the edge functions' coefficients of x, of y and the constants, per vertex.
    inline Barycentrics barycentrics(
        const f32v (&cx)[3],
        const f32v (&cy)[3],
        const f32v (&c)[3],
        const f32v &px,
        const f32v &py,
        float ndc_x,
        float ndc_y
    ) noexcept
    {
        Barycentrics out;
        f32v e[3];
        for (size_t k = 0; k < 3; ++k)
        {
            e[k] = (cx[k] * px) + (cy[k] * py) + c[k];
        }
        const f32v sum = e[0] + e[1] + e[2];
        const f32v sum_x = cx[0] + cx[1] + cx[2];
        const f32v sum_y = cy[0] + cy[1] + cy[2];
        // A pixel center on the triangle's horizon line (a sum of 0) cannot be covered; the
        // centroid keeps it finite should the snapped raster cover it anyway.
        const simd::m32v finite = sum != 0.0f;
        const f32v reciprocal = 1.0f / simd::select(finite, sum, f32v(1.0f));
        for (size_t k = 0; k < 3; ++k)
        {
            out.b[k] = simd::select(finite, e[k] * reciprocal, f32v(1.0f / 3.0f));
            // d(E_k / S) = (dE_k - b_k dS) / S, and NDC y runs against pixel rows.
            out.dx[k] = (cx[k] - (out.b[k] * sum_x)) * reciprocal * ndc_x;
            out.dy[k] = (cy[k] - (out.b[k] * sum_y)) * reciprocal * -ndc_y;
        }
        return out;
    }

    // The slot's coordinates through its transform, v-up to the image's t-down, from the vertices'
    // coordinates `u` and `v` in the slot's set.
    inline texture::Coords
    slot_coords(const ShadeSlot &slot, const Barycentrics &bc, const f32v (&u)[3], const f32v (&v)[3]) noexcept
    {
        f32v u_at(0.0f);
        f32v v_at(0.0f);
        f32v du_dx(0.0f);
        f32v dv_dx(0.0f);
        f32v du_dy(0.0f);
        f32v dv_dy(0.0f);
        for (size_t k = 0; k < 3; ++k)
        {
            u_at = u_at + (bc.b[k] * u[k]);
            v_at = v_at + (bc.b[k] * v[k]);
            du_dx = du_dx + (bc.dx[k] * u[k]);
            dv_dx = dv_dx + (bc.dx[k] * v[k]);
            du_dy = du_dy + (bc.dy[k] * u[k]);
            dv_dy = dv_dy + (bc.dy[k] * v[k]);
        }
        const float *t = slot.transform;
        texture::Coords c;
        c.s = (u_at * t[0]) + (v_at * t[1]) + t[2];
        c.t = 1.0f - ((u_at * t[3]) + (v_at * t[4]) + t[5]);
        c.ds_dx = (du_dx * t[0]) + (dv_dx * t[1]);
        c.dt_dx = -((du_dx * t[3]) + (dv_dx * t[4]));
        c.ds_dy = (du_dy * t[0]) + (dv_dy * t[1]);
        c.dt_dy = -((du_dy * t[3]) + (dv_dy * t[4]));
        return c;
    }

    // The texture of `slot` at `c`; `srgb` decodes RGBA8 color through the table first, as the
    // GPU's sRGB views do. 16-bit images read as sRGB were decoded to linear by prep.
    inline wide::real4
    sample_slot(const ShadeSlot &slot, const texture::Coords &c, bool srgb, const float *table) noexcept
    {
        const ShadeTexture &tex = *slot.texture;
        switch (tex.format)
        {
        case prep::TexelFormat::RGBA8:
            return srgb ? texture::sample<prep::TexelFormat::RGBA8, true>(tex, c, table)
                        : texture::sample<prep::TexelFormat::RGBA8, false>(tex, c, table);
        case prep::TexelFormat::RGBA16:
            return texture::sample<prep::TexelFormat::RGBA16, false>(tex, c, table);
        case prep::TexelFormat::RGBA16F:
            return texture::sample<prep::TexelFormat::RGBA16F, false>(tex, c, table);
        case prep::TexelFormat::RGBA32F:
            break;
        }
        return texture::sample<prep::TexelFormat::RGBA32F, false>(tex, c, table);
    }

    inline f32v channel_of(const wide::real4 &v, prep::Channel channel) noexcept
    {
        switch (channel)
        {
        case prep::Channel::R:
            return v.x;
        case prep::Channel::G:
            return v.y;
        case prep::Channel::B:
            return v.z;
        case prep::Channel::A:
            return v.w;
        case prep::Channel::Luminance:
            break;
        }
        // Rec. 709 weights on the stored channels, as prep reads luminance.
        return (v.x * 0.2126f) + (v.y * 0.7152f) + (v.z * 0.0722f);
    }

    // The material's resolved opacity: its factor, times the opacity slot's channel at the
    // vertices' coordinates `u` and `v` in that slot's set when it has a texture, times the
    // vertices' color alpha `alpha`. Alpha is not color, so the slot samples without the sRGB
    // decode, which leaves alpha as it is.
    inline f32v opacity(
        const ShadeMaterial &m, const Barycentrics &bc, const f32v (&u)[3], const f32v (&v)[3], const f32v (&alpha)[3]
    ) noexcept
    {
        f32v source(1.0f);
        if (m.opacity_slot.texture != nullptr)
        {
            const ShadeSlot &slot = m.opacity_slot;
            source = channel_of(sample_slot(slot, slot_coords(slot, bc, u, v), false, nullptr), slot.channel);
        }
        return wide::resolved_opacity(f32v(m.opacity), source, bc.at(alpha));
    }

    // Points and segments, which the raster, shading, the AO prepass and the Wireframe pass rebuild
    // from their vertices in every tile they reach.

    // Pixels to 1/256 pixel as the front end snaps triangle vertices (setup_isa.cpp): half away
    // from zero, within +-32767 pixels.
    inline i32v snap(const f32v &pixels) noexcept
    {
        constexpr float limit = 32767.0f;
        const f32v v = simd::max(simd::min(pixels, limit), -limit) * static_cast<float>(SUBPIXEL_ONE);
        const i32v whole = simd::trunc_to_i32(v);
        const f32v rest = v - simd::to_f32(whole);
        return whole + simd::select(rest >= 0.5f, i32v(1), i32v(0)) - simd::select(rest <= -0.5f, i32v(1), i32v(0));
    }

    // Division by SUBPIXEL_ONE rounding toward negative infinity: C++20 shifts signed values
    // arithmetically.
    template <class T> T floor_div_subpixel(T value) noexcept
    {
        static_assert(SUBPIXEL_ONE == 256);
        return value >> 8; // NOLINT(hicpp-signed-bitwise)
    }

    // A convex quad as the raster covers two triangles that split it: pixel (x, y) is covered when
    // c[k] + a[k] x + b[k] y >= 0 for all four edges, with TriangleSetup's units and top-left rule.
    // The bounds are the pixels whose centers its snapped corners' bounds hold, within the frame.
    struct Quad
    {
        int32_t a[4] = {};
        int32_t b[4] = {};
        int64_t c[4] = {};
        int32_t min_x = 0;
        int32_t min_y = 0;
        int32_t max_x = -1;
        int32_t max_y = -1;
    };

    // The quad through corners (x, y) in render pixels, in order with its inside on the left of
    // each edge (+y down), where the edge functions are positive. Snapped corners that enclose no
    // area leave no pixel center where all four hold. False when its bounds hold no pixel center of
    // the frame.
    inline bool quad_of(const float (&x)[4], const float (&y)[4], int32_t width, int32_t height, Quad &q) noexcept
    {
        static_assert(LANES >= 8);
        alignas(LANE_ALIGN) const float corners[LANES] = { x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3] };
        alignas(LANE_ALIGN) int32_t snapped[LANES];
        simd::store(snapped, snap(simd::load(corners)));
        const int32_t sx[4] = { snapped[0], snapped[1], snapped[2], snapped[3] };
        const int32_t sy[4] = { snapped[4], snapped[5], snapped[6], snapped[7] };
        for (size_t k = 0; k < 4; ++k)
        {
            const size_t to = (k + 1) % 4;
            const int64_t dx = int64_t{ sx[to] } - sx[k];
            const int64_t dy = int64_t{ sy[to] } - sy[k];
            // Not a top-left edge, as flags: an edge's direction is random from one segment to the
            // next, which a branch on it would mispredict.
            const auto exclusive = static_cast<int64_t>(
                static_cast<unsigned>(dy > 0) | (static_cast<unsigned>(dy == 0) & static_cast<unsigned>(dx <= 0))
            );
            const int64_t at_origin = (dy * sx[k]) - (dx * sy[k]);
            q.a[k] = static_cast<int32_t>(-dy);
            q.b[k] = static_cast<int32_t>(dx);
            q.c[k] = floor_div_subpixel(at_origin + ((dx - dy) * SUBPIXEL_HALF) - exclusive);
        }
        const auto [left, right] = std::minmax({ sx[0], sx[1], sx[2], sx[3] });
        const auto [top, bottom] = std::minmax({ sy[0], sy[1], sy[2], sy[3] });
        q.min_x = std::max(floor_div_subpixel(left - SUBPIXEL_HALF + SUBPIXEL_ONE - 1), 0);
        q.max_x = std::min(floor_div_subpixel(right - SUBPIXEL_HALF), width - 1);
        q.min_y = std::max(floor_div_subpixel(top - SUBPIXEL_HALF + SUBPIXEL_ONE - 1), 0);
        q.max_y = std::min(floor_div_subpixel(bottom - SUBPIXEL_HALF), height - 1);
        return q.min_x <= q.max_x && q.min_y <= q.max_y;
    }

    // The square quad_of builds from corners (x - half, y - half), (x + half, y - half),
    // (x + half, y + half), (x - half, y + half): its top and left edges are the top-left ones, so
    // it covers the pixels with l <= 256 x + 128 < r and t <= 256 y + 128 < b. The bounds hold
    // exactly those, and the edge functions stay 0, which covers every pixel within them.
    inline bool square_of(float x, float y, float half, int32_t width, int32_t height, Quad &q) noexcept
    {
        static_assert(LANES >= 8);
        alignas(LANE_ALIGN)
            const float corners[LANES] = { x - half, x + half, y - half, y + half, 0.0f, 0.0f, 0.0f, 0.0f };
        alignas(LANE_ALIGN) int32_t snapped[LANES];
        simd::store(snapped, snap(simd::load(corners)));
        if (snapped[0] == snapped[1] || snapped[2] == snapped[3])
        {
            return false;
        }
        q = Quad{};
        q.min_x = std::max(floor_div_subpixel(snapped[0] - SUBPIXEL_HALF + SUBPIXEL_ONE - 1), 0);
        q.max_x = std::min(floor_div_subpixel(snapped[1] - SUBPIXEL_HALF - 1), width - 1);
        q.min_y = std::max(floor_div_subpixel(snapped[2] - SUBPIXEL_HALF + SUBPIXEL_ONE - 1), 0);
        q.max_y = std::min(floor_div_subpixel(snapped[3] - SUBPIXEL_HALF - 1), height - 1);
        return q.min_x <= q.max_x && q.min_y <= q.max_y;
    }

    // A quad's edge functions over successive rows of LANES-pixel groups from pixel (x, y) on. Each
    // row's values start from int64 ones clamped to +-2^30, which keeps every sign while the steps
    // to the other lanes and groups of a tile, below 32 |a[k]| < 2^29, stay within int32.
    class QuadRows
    {
      public:
        QuadRows(const Quad &q, int32_t x, int32_t y) noexcept
        {
            for (size_t k = 0; k < 4; ++k)
            {
                m_edge[k] = q.c[k] + (int64_t{ q.a[k] } * x) + (int64_t{ q.b[k] } * y);
                m_a[k] = q.a[k];
                m_b[k] = q.b[k];
            }
        }

        // Loads the current row's values at pixels x + lane and moves to the next row.
        void next(const i32v &lanes) noexcept
        {
            constexpr int64_t bound = 1'073'741'824;
            for (size_t k = 0; k < 4; ++k)
            {
                m_row[k] = i32v(static_cast<int32_t>(std::clamp(m_edge[k], -bound, bound))) + (lanes * m_a[k]);
                m_edge[k] += m_b[k];
            }
        }

        // The lanes of the loaded row's pixels x + offset + lane that the quad covers.
        [[nodiscard]] simd::m32v covers(int32_t offset) const noexcept
        {
            i32v sign_bits(0);
            for (size_t k = 0; k < 4; ++k)
            {
                sign_bits = sign_bits | (m_row[k] + i32v(offset * m_a[k]));
            }
            return sign_bits >= 0;
        }

      private:
        int64_t m_edge[4] = {};
        int32_t m_a[4] = {};
        int32_t m_b[4] = {};
        i32v m_row[4] = { i32v(0), i32v(0), i32v(0), i32v(0) };
    };

    // One point or segment. Segment ends are clipped to the near plane and the guard band, as
    // triangles are, then projected.
    struct Element
    {
        ElementKind kind = ElementKind::CirclePoints;
        // Render pixels, +y down: a point's center, or the ends of the clipped segment.
        float x[2] = {};
        float y[2] = {};
        float depth[2] = {}; // reverse-Z
        // Segments: the clipped ends' clip w and their places on the whole segment, 0 at its first
        // vertex and 1 at its second.
        float w[2] = {};
        float along[2] = {};
        // Segments: (b - a) / |b - a|^2, whose dot product with p - a places pixel p along it, and
        // the unit normal (nx, ny), whose dot product with p - a is p's signed distance to its line.
        float step_x = 0.0f;
        float step_y = 0.0f;
        float nx = 0.0f;
        float ny = 0.0f;
        // Points: the center's clip z and w.
        float clip_z = 0.0f;
        float clip_w = 0.0f;
        float half = 0.5f; // render pixels: half the side or the width
        Quad quad;
    };

    // The vertices of element `element` of a draw whose primitive has `indices`: a point's vertex
    // twice, a segment's ends, or for Wire the edge from corner i of triangle element / 3 to corner
    // i + 1, with i = element % 3.
    inline void element_vertices(ElementKind kind, const uint32_t *indices, uint32_t element, uint32_t (&v)[2]) noexcept
    {
        switch (kind)
        {
        case ElementKind::Triangles:
        case ElementKind::CirclePoints:
        case ElementKind::SpherePoints:
            v[0] = v[1] = element;
            return;
        case ElementKind::Lines:
            v[0] = indices[size_t{ element } * 2];
            v[1] = indices[(size_t{ element } * 2) + 1];
            return;
        case ElementKind::Wire:
            break;
        }
        const size_t first = size_t{ element } - (element % 3);
        v[0] = indices[element];
        v[1] = indices[first + ((element + 1) % 3)];
    }

    // The element of `kind` from local vertices `p0` and `p1` through clip rows `rows`, with `half`
    // the half side or width. False when it is dropped. Leaves the quad to element_quad.
    inline bool element_of(
        const FrameInputs &f,
        const float (&rows)[4][4],
        ElementKind kind,
        float half,
        const vec3 &p0,
        const vec3 &p1,
        Element &e
    ) noexcept
    {
        e.kind = kind;
        e.half = half;
        const auto width = static_cast<float>(f.view.width);
        const auto height = static_cast<float>(f.view.height);
        const float a[4] = { affine(rows[0], p0), affine(rows[1], p0), affine(rows[2], p0), affine(rows[3], p0) };
        if (kind == ElementKind::CirclePoints || kind == ElementKind::SpherePoints)
        {
            const float depth = a[2] / a[3];
            if (!(a[3] > 0.0f) || !(depth >= 0.0f) || !(depth <= 1.0f))
            {
                return false;
            }
            const float x = ((a[0] / a[3] * 0.5f) + 0.5f) * width;
            const float y = (0.5f - (a[1] / a[3] * 0.5f)) * height;
            if (!std::isfinite(x) || !std::isfinite(y))
            {
                return false;
            }
            e.x[0] = e.x[1] = x;
            e.y[0] = e.y[1] = y;
            e.depth[0] = e.depth[1] = depth;
            e.clip_z = a[2];
            e.clip_w = a[3];
            return true;
        }
        const float b[4] = { affine(rows[0], p1), affine(rows[1], p1), affine(rows[2], p1), affine(rows[3], p1) };
        const float guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / width);
        const float guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / height);
        const auto distances = [guard_x, guard_y](const float(&v)[4], float(&d)[5])
        {
            d[0] = v[3] - v[2];
            d[1] = (guard_x * v[3]) - v[0];
            d[2] = (guard_x * v[3]) + v[0];
            d[3] = (guard_y * v[3]) - v[1];
            d[4] = (guard_y * v[3]) + v[1];
        };
        float da[5];
        float db[5];
        distances(a, da);
        distances(b, db);
        float first = 0.0f;
        float last = 1.0f;
        for (size_t k = 0; k < 5; ++k)
        {
            if (!(da[k] >= 0.0f) && !(db[k] >= 0.0f))
            {
                return false;
            }
            if (!(da[k] >= 0.0f))
            {
                first = std::max(first, da[k] / (da[k] - db[k]));
            }
            else if (!(db[k] >= 0.0f))
            {
                last = std::min(last, da[k] / (da[k] - db[k]));
            }
        }
        if (!(first <= last))
        {
            return false;
        }
        e.along[0] = first;
        e.along[1] = last;
        for (size_t end = 0; end < 2; ++end)
        {
            const float t = e.along[end];
            float v[4];
            for (size_t r = 0; r < 4; ++r)
            {
                v[r] = a[r] + ((b[r] - a[r]) * t);
            }
            const float inverse_w = 1.0f / v[3];
            e.x[end] = ((v[0] * inverse_w * 0.5f) + 0.5f) * width;
            e.y[end] = (0.5f - (v[1] * inverse_w * 0.5f)) * height;
            e.depth[end] = v[2] * inverse_w;
            e.w[end] = v[3];
        }
        const float dx = e.x[1] - e.x[0];
        const float dy = e.y[1] - e.y[0];
        const float squared = (dx * dx) + (dy * dy);
        if (!(squared > 0.0f) || !std::isfinite(squared))
        {
            return false;
        }
        const float inverse_squared = 1.0f / squared;
        const float inverse_length = std::sqrt(inverse_squared);
        e.step_x = dx * inverse_squared;
        e.step_y = dy * inverse_squared;
        e.nx = -dy * inverse_length;
        e.ny = dx * inverse_length;
        return true;
    }

    // The quad of an element that element_of built; a Wire segment's reaches half a pixel past its
    // half width. False when it covers no pixel center of the frame.
    inline bool element_quad(const FrameInputs &f, Element &e) noexcept
    {
        const auto width = static_cast<int32_t>(f.view.width);
        const auto height = static_cast<int32_t>(f.view.height);
        if (e.kind == ElementKind::CirclePoints || e.kind == ElementKind::SpherePoints)
        {
            return square_of(e.x[0], e.y[0], e.half, width, height, e.quad);
        }
        const float reach = e.kind == ElementKind::Wire ? e.half + 0.5f : e.half;
        const float ox = e.nx * reach;
        const float oy = e.ny * reach;
        // Corners a + o, a - o, b - o, b + o, with o along the normal (nx, ny), have the inside on
        // the left of each edge.
        const float cx[4] = { e.x[0] + ox, e.x[0] - ox, e.x[1] - ox, e.x[1] + ox };
        const float cy[4] = { e.y[0] + oy, e.y[0] - oy, e.y[1] - oy, e.y[1] + oy };
        return quad_of(cx, cy, width, height, e.quad);
    }

    // Where pixel centers (px, py), in render pixels, project onto a segment: 0 at its clipped
    // first end, 1 at its second, linear on screen. T is float or f32v.
    template <class T> T screen_along(const Element &e, const T &px, const T &py) noexcept
    {
        using std::max;
        using std::min;
        const T u = ((px - e.x[0]) * e.step_x) + ((py - e.y[0]) * e.step_y);
        return min(max(u, T(0.0f)), T(1.0f));
    }

    // The place on the whole segment of screen place `u`, perspective-correct.
    template <class T> T segment_along(const Element &e, const T &u) noexcept
    {
        const T first = u * e.w[0];
        const T t = first / (((1.0f - u) * e.w[1]) + first);
        return e.along[0] + (t * (e.along[1] - e.along[0]));
    }

    // A point's offset of pixel centers (px, py) from its center over its half side, on screen
    // axes with y up.
    template <class T> void sphere_offset(const Element &e, const T &px, const T &py, T &rx, T &ry) noexcept
    {
        const float inverse_half = 1.0f / e.half;
        rx = (px - e.x[0]) * inverse_half;
        ry = (e.y[0] - py) * inverse_half;
    }

    // The impostor normal at pixel center (px, py), camera-relative world and unit: toward the eye
    // for circles and segments, and over a sphere point
    // rho.x * right + rho.y * up + sqrt(1 - |rho|^2) * toward the eye.
    inline void element_normal(const FrameInputs &f, const Element &e, float px, float py, float (&n)[3]) noexcept
    {
        if (e.kind != ElementKind::SpherePoints)
        {
            n[0] = f.view.toward_eye[0];
            n[1] = f.view.toward_eye[1];
            n[2] = f.view.toward_eye[2];
            return;
        }
        float rx = 0.0f;
        float ry = 0.0f;
        sphere_offset(e, px, py, rx, ry);
        const float toward = std::sqrt(std::max(1.0f - ((rx * rx) + (ry * ry)), 0.0f));
        for (size_t c = 0; c < 3; ++c)
        {
            n[c] = (rx * f.view.right[c]) + (ry * f.view.up[c]) + (toward * f.view.toward_eye[c]);
        }
    }

    // The draw of element `element` of a pass from its `count` draws, from the one at `cursor` on:
    // a tile's element entries come in submission order, so the cursor only moves forward.
    inline const ElementDraw &
    element_draw(const ElementDraw *draws, size_t count, size_t element, size_t &cursor) noexcept
    {
        const ElementDraw *d = draws + cursor;
        if (element >= d->first + (size_t{ d->count } * d->instance_count))
        {
            d = std::prev(std::upper_bound(
                d, draws + count, element, [](size_t e, const ElementDraw &draw) { return e < draw.first; }
            ));
            cursor = static_cast<size_t>(d - draws);
        }
        return *d;
    }

    // The draw-instance of element `local` of `draw`, counted from its first, and in `index` the
    // element within that instance's.
    inline uint32_t element_instance(const ElementDraw &draw, size_t local, uint32_t &index) noexcept
    {
        if (draw.instance_count == 1)
        {
            index = static_cast<uint32_t>(local);
            return draw.first_instance;
        }
        index = static_cast<uint32_t>(local % draw.count);
        return draw.first_instance + static_cast<uint32_t>(local / draw.count);
    }

    // The depth an element writes at pixel centers (px, py) it covers.
    inline f32v element_depth(const FrameInputs &f, const Element &e, const f32v &px, const f32v &py) noexcept
    {
        switch (e.kind)
        {
        case ElementKind::SpherePoints:
        {
            // The front of the sphere, `r` world units toward the eye from the center at the
            // center's depth, r * sqrt(1 - |rho|^2) at the pixel; nearer than the near plane
            // writes the near plane's depth.
            f32v rx;
            f32v ry;
            sphere_offset(e, px, py, rx, ry);
            const f32v rest = simd::max(1.0f - ((rx * rx) + (ry * ry)), f32v(0.0f));
            const f32v toward = simd::sqrt(rest) * (e.half * f.view.pixel_world * e.clip_w);
            const f32v depth =
                (e.clip_z + (toward * f.view.toward_eye_z)) / (e.clip_w + (toward * f.view.toward_eye_w));
            return simd::min(depth, f32v(1.0f));
        }
        case ElementKind::Lines:
        case ElementKind::Wire:
            return e.depth[0] + (screen_along(e, px, py) * (e.depth[1] - e.depth[0]));
        case ElementKind::Triangles:
        case ElementKind::CirclePoints:
            break;
        }
        return { e.depth[0] };
    }

    // The lanes of `quad`, which QuadRows::covers gave for pixel centers (px, py), that an element
    // covers: all of them, or for points those within its half side of the center.
    inline simd::m32v element_covers(const Element &e, const simd::m32v &quad, const f32v &px, const f32v &py) noexcept
    {
        if (e.kind != ElementKind::CirclePoints && e.kind != ElementKind::SpherePoints)
        {
            return quad;
        }
        const f32v dx = px - e.x[0];
        const f32v dy = py - e.y[0];
        return quad & (((dx * dx) + (dy * dy)) <= f32v(e.half * e.half));
    }
} // namespace reconstruct

#endif
