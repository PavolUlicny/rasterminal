// The pixel reconstruction of PLAN 5.4.1 that the masked raster (raster_isa.cpp), shading
// (shade_isa.cpp) and the AO normal prepass (ao_isa.cpp) run, so a masked pixel's opacity reads
// the barycentrics, derivatives and texels shading would, and AO the normals shading has: a
// triangle of a draw-instance from its clip-space vertices, material slots sampled through it,
// and the resolved opacity of PLAN 5.4.2.
//
// Include inside a per-ISA level namespace after simd/simd.h, shared_math.h and texture_sample.h,
// and after shading.h outside it. No include guard: each per-ISA source includes it once.

namespace reconstruct
{
    using simd::f32x8;
    using simd::i32x8;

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
    // ShadeFrame::ndc_x and ndc_y.
    inline f32x8 center_x(const i32x8 &x, float ndc_x) noexcept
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
        f32x8 b[3];
        f32x8 dx[3];
        f32x8 dy[3];

        [[nodiscard]] f32x8 at(const f32x8 (&v)[3]) const noexcept
        {
            return (b[0] * v[0]) + (b[1] * v[1]) + (b[2] * v[2]);
        }
    };

    // From the edge functions' coefficients of x, of y and the constants, per vertex.
    inline Barycentrics barycentrics(
        const f32x8 (&cx)[3],
        const f32x8 (&cy)[3],
        const f32x8 (&c)[3],
        const f32x8 &px,
        const f32x8 &py,
        float ndc_x,
        float ndc_y
    ) noexcept
    {
        Barycentrics out;
        f32x8 e[3];
        for (size_t k = 0; k < 3; ++k)
        {
            e[k] = (cx[k] * px) + (cy[k] * py) + c[k];
        }
        const f32x8 sum = e[0] + e[1] + e[2];
        const f32x8 sum_x = cx[0] + cx[1] + cx[2];
        const f32x8 sum_y = cy[0] + cy[1] + cy[2];
        // A pixel center on the triangle's horizon line (a sum of 0) cannot be covered; the
        // centroid keeps it finite should the snapped raster cover it anyway.
        const simd::m32x8 finite = sum != 0.0f;
        const f32x8 reciprocal = 1.0f / simd::select(finite, sum, f32x8(1.0f));
        for (size_t k = 0; k < 3; ++k)
        {
            out.b[k] = simd::select(finite, e[k] * reciprocal, f32x8(1.0f / 3.0f));
            // d(E_k / S) = (dE_k - b_k dS) / S, and NDC y runs against pixel rows.
            out.dx[k] = (cx[k] - (out.b[k] * sum_x)) * reciprocal * ndc_x;
            out.dy[k] = (cy[k] - (out.b[k] * sum_y)) * reciprocal * -ndc_y;
        }
        return out;
    }

    // The slot's coordinates through its transform, v-up to the image's t-down, from the vertices'
    // coordinates `u` and `v` in the slot's set.
    inline texture::Coords
    slot_coords(const ShadeSlot &slot, const Barycentrics &bc, const f32x8 (&u)[3], const f32x8 (&v)[3]) noexcept
    {
        f32x8 u_at(0.0f);
        f32x8 v_at(0.0f);
        f32x8 du_dx(0.0f);
        f32x8 dv_dx(0.0f);
        f32x8 du_dy(0.0f);
        f32x8 dv_dy(0.0f);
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

    inline f32x8 channel_of(const wide::real4 &v, prep::Channel channel) noexcept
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
    inline f32x8 opacity(
        const ShadeMaterial &m,
        const Barycentrics &bc,
        const f32x8 (&u)[3],
        const f32x8 (&v)[3],
        const f32x8 (&alpha)[3]
    ) noexcept
    {
        f32x8 source(1.0f);
        if (m.opacity_slot.texture != nullptr)
        {
            const ShadeSlot &slot = m.opacity_slot;
            source = channel_of(sample_slot(slot, slot_coords(slot, bc, u, v), false, nullptr), slot.channel);
        }
        return wide::resolved_opacity(f32x8(m.opacity), source, bc.at(alpha));
    }
} // namespace reconstruct
