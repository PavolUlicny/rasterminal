#if defined(RT_SHADE_ATTRIBUTES_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_ATTRIBUTES_H
#undef RT_SHADE_ATTRIBUTES_H
#else
#define RT_SHADE_ATTRIBUTES_H
#endif

// The triangles a batch shows, one per lane, and what the pixels read of them: where they are hit
// and the vertex attributes there. Points and lines take the same path as impostors.
// Needs: data/frame.h, data/materials.h, data/scene.h, data/tile.h, data/triangles.h,
// Needs: src/math/linalg.h, src/platform/compiler.h, src/prep/prepared_scene.h, <algorithm>, <array>, <bit>

#include "src/render/cpu/geometry/reconstruct.h" // IWYU pragma: export
#include "src/render/cpu/shade/batch.h"          // IWYU pragma: export

namespace shading
{
    // The corners of each lane's triangle, set up for every pixel that shows it. Attributes are
    // indexed [component][corner]. A pass keeps one over all its batches, so that lanes whose
    // triangle stays the same are not set up again.
    struct TriangleLanes
    {
        // The ids of the lanes; no pixel shows NO_GEOMETRY.
        u32v instance;
        u32v primitive;
        const ShadeInstance *in[LANES] = {};
        uint32_t index[3][LANES] = {}; // the corners' vertices

        f32v edge[3][3]; // reconstruct::clip_edges, [corner][coefficient]
        // With NEEDS_NORMALS. Positions are camera-relative. Normals point toward the viewer's side
        // of the triangle: a back-facing surface's are flipped. `normal` is 0 where the primitive has
        // none.
        f32v position[3][3];
        f32v normal[3][3];
        f32v geometric[3];
        // With NEEDS_COLORS: the lanes whose primitives have colors, and with any_colored all of them.
        // The others show white, which times_vertex_color and vertex_alpha know.
        m32v colored;
        f32v color[3][3];
        f32v alpha[3];
        // With NEEDS_TANGENTS: 0 where the primitive has no tangents, whose normal map does nothing. The
        // mesh's normals and tangents give the lengths that the instance's matrices change.
        f32v tangent[3][3];
        f32v handedness[3];
        f32v mesh_normal[3][3];
        f32v mesh_tangent[3][3];
        // u and v per texel group of the batch's program: 0 where the primitive lacks the set.
        f32v uv[SHADE_SLOTS][2][3];

        // The last point or segment set up, which neighboring pixels mostly share.
        const ShadeInstance *element_of = nullptr;
        uint32_t element_index = 0;
        bool one_material = false; // every lane shows in[0]'s
        bool any_colored = false;
        reconstruct::Element element;

        TriangleLanes() noexcept : instance(NO_GEOMETRY), primitive(0) {}
    };

    // Row `row(instance)` of a matrix, N floats, of each lane's instance; `one` when all are in[0].
    template <size_t N, class Row>
    SIMD_INLINE void
    matrix_row(const ShadeInstance *const (&in)[LANES], bool one, const Row &row, f32v (&out)[N]) noexcept
    {
        if (one)
        {
            const float *v = row(*in[0]);
            for (size_t c = 0; c < N; ++c)
            {
                out[c] = f32v(v[c]);
            }
        }
        else if constexpr (N == 4)
        {
            simd::load_rows4([&](int l) SIMD_LAMBDA { return row(*in[l]); }, out);
        }
        else
        {
            simd::load_rows3([&](int l) SIMD_LAMBDA { return row(*in[l]); }, out);
        }
    }

    inline void cross3(const f32v (&a)[3], const f32v (&b)[3], f32v (&out)[3]) noexcept
    {
        out[0] = (a[1] * b[2]) - (a[2] * b[1]);
        out[1] = (a[2] * b[0]) - (a[0] * b[2]);
        out[2] = (a[0] * b[1]) - (a[1] * b[0]);
    }

    // The edge functions and the sign that turns normals toward the viewer's side, 1 for a triangle
    // that winds counterclockwise on screen, as reconstruct::clip_edges gives them.
    inline f32v load_edges(TriangleLanes &t, bool one, const f32v (&corner)[3][3]) noexcept
    {
        f32v clip[3][4];
        for (size_t r = 0; r < 3; ++r)
        {
            const size_t from = r == 2 ? 3 : r;
            matrix_row(t.in, one, [from](const ShadeInstance &i) SIMD_LAMBDA { return i.clip_rows[from]; }, clip[r]);
        }
        f32v at[3][3];
        for (size_t k = 0; k < 3; ++k)
        {
            const f32v(&p)[3] = corner[k];
            for (size_t r = 0; r < 3; ++r)
            {
                at[k][r] = (clip[r][0] * p[0]) + (clip[r][1] * p[1]) + (clip[r][2] * p[2]) + clip[r][3];
            }
        }
        for (size_t k = 0; k < 3; ++k)
        {
            cross3(at[(k + 1) % 3], at[(k + 2) % 3], t.edge[k]);
        }
        const f32v determinant = (t.edge[0][0] * at[0][0]) + (t.edge[0][1] * at[0][1]) + (t.edge[0][2] * at[0][2]);
        return simd::select(determinant < 0.0f, f32v(-1.0f), f32v(1.0f));
    }

    // The positions and normals, and with `mapped` the tangent frames, of lanes whose local corners
    // are `corner`. The lanes `elements` get no tangents.
    inline void load_frames(
        TriangleLanes &t, bool one, const f32v (&corner)[3][3], const f32v &sign, bool mapped, uint32_t elements
    ) noexcept
    {
        f32v world[3][4];
        f32v cofactor[3][3];
        for (size_t r = 0; r < 3; ++r)
        {
            matrix_row(t.in, one, [r](const ShadeInstance &i) SIMD_LAMBDA { return i.rows[r]; }, world[r]);
            matrix_row(t.in, one, [r](const ShadeInstance &i) SIMD_LAMBDA { return i.normal_rows[r]; }, cofactor[r]);
        }
        f32v e1[3];
        f32v e2[3];
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t k = 0; k < 3; ++k)
            {
                const f32v(&p)[3] = corner[k];
                t.position[r][k] = (world[r][0] * p[0]) + (world[r][1] * p[1]) + (world[r][2] * p[2]) + world[r][3];
            }
            e1[r] = t.position[r][1] - t.position[r][0];
            e2[r] = t.position[r][2] - t.position[r][0];
        }
        // Mirrored instances need no extra flip: their cofactor already turns the normals along with
        // the winding.
        cross3(e1, e2, t.geometric);
        for (f32v &c : t.geometric)
        {
            c = c * sign;
        }

        const vec3 no_normal;
        const vec4 no_tangent;
        uint32_t framed = 0;
        for (size_t l = 0; l < LANES; ++l)
        {
            framed |= mapped && t.in[l]->tangents != nullptr ? 1U << l : 0U;
        }
        framed &= ~elements;
        f32v turn = sign;
        if (framed != 0)
        {
            // With d the determinant's sign, the front face's frame is n_f = d C n (the cofactor
            // normal follows the winding, which a mirror turns to the back), t_f = M t and
            // w_f = d w: under a mirror cross(n_f, t_f) reverses against the mirrored bitangent
            // M b. Shading wants normal_mapped(n_f, t_f, w_f) times the facing f = sign d, and
            // negating all three arguments negates the result, so the frame here is
            // f n_f = sign C n, f t_f = sign d M t and f w_f = sign w. The tangent also takes C's power
            // of two, which keeps its length in range.
            alignas(LANE_ALIGN) std::array<float, LANES> scale;
            for (size_t l = 0; l < LANES; ++l)
            {
                scale[l] = t.in[l]->tangent_scale;
            }
            turn = sign * simd::load(scale.data());
        }
        const m32v has_frame = simd::lanes_of(framed);
        for (size_t k = 0; k < 3; ++k)
        {
            f32v v[3];
            simd::load_rows3(
                [&](int l) SIMD_LAMBDA
                { return &(t.in[l]->normals != nullptr ? t.in[l]->normals + t.index[k][l] : &no_normal)->x; }, v
            );
            for (size_t r = 0; r < 3; ++r)
            {
                t.normal[r][k] = sign * ((cofactor[r][0] * v[0]) + (cofactor[r][1] * v[1]) + (cofactor[r][2] * v[2]));
            }
            if (framed != 0)
            {
                f32v w[4];
                simd::load_rows4(
                    [&](int l) SIMD_LAMBDA
                    { return &(t.in[l]->tangents != nullptr ? t.in[l]->tangents + t.index[k][l] : &no_tangent)->x; }, w
                );
                for (size_t r = 0; r < 3; ++r)
                {
                    const f32v tangent = turn * ((world[r][0] * w[0]) + (world[r][1] * w[1]) + (world[r][2] * w[2]));
                    t.tangent[r][k] = simd::select(has_frame, tangent, f32v(0.0f));
                    t.mesh_tangent[r][k] = w[r];
                    t.mesh_normal[r][k] = v[r];
                }
                t.handedness[k] = simd::select(has_frame, sign * w[3], f32v(0.0f));
            }
            else if (mapped)
            {
                for (size_t r = 0; r < 3; ++r)
                {
                    t.tangent[r][k] = t.mesh_tangent[r][k] = t.mesh_normal[r][k] = f32v(0.0f);
                }
                t.handedness[k] = f32v(0.0f);
            }
        }
    }

    inline void load_colors(TriangleLanes &t) noexcept
    {
        constexpr float unorm16 = 1.0f / 65535.0f;
        uint32_t colored = 0;
        for (size_t l = 0; l < LANES; ++l)
        {
            colored |= t.in[l]->colors != nullptr ? 1U << l : 0U;
        }
        t.any_colored = colored != 0;
        if (!t.any_colored)
        {
            return;
        }
        t.colored = simd::lanes_of(colored);
        for (size_t k = 0; k < 3; ++k)
        {
            alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 4> c{};
            for (size_t l = 0; l < LANES; ++l)
            {
                if ((colored >> l & 1U) != 0)
                {
                    const prep::Color16 &from = t.in[l]->colors[t.index[k][l]];
                    c[0][l] = static_cast<float>(from.r) * unorm16;
                    c[1][l] = static_cast<float>(from.g) * unorm16;
                    c[2][l] = static_cast<float>(from.b) * unorm16;
                    c[3][l] = static_cast<float>(from.a) * unorm16;
                }
            }
            for (size_t r = 0; r < 3; ++r)
            {
                t.color[r][k] = simd::load(c[r].data());
            }
            t.alpha[k] = simd::load(c[3].data());
        }
    }

    inline void load_coordinates(TriangleLanes &t, const ShadeProgram &program) noexcept
    {
        const vec2 none;
        for (size_t g = 0; g < program.groups; ++g)
        {
            const TexelGroup &group = program.group[g];
            // Groups that differ in more than their UV set share its coordinates.
            size_t same = 0;
            while (program.group[same].uv_set != group.uv_set)
            {
                ++same;
            }
            for (size_t k = 0; k < 3; ++k)
            {
                if (same < g)
                {
                    t.uv[g][0][k] = t.uv[same][0][k];
                    t.uv[g][1][k] = t.uv[same][1][k];
                    continue;
                }
                const simd::Pair<f32v> uv = simd::load_pairs(
                    [&](int l) SIMD_LAMBDA
                    {
                        const vec2 *uvs = t.in[l]->uvs[group.uv_set];
                        return &(uvs != nullptr ? uvs + t.index[k][l] : &none)->x;
                    }
                );
                t.uv[g][0][k] = uv.first;
                t.uv[g][1][k] = uv.second;
            }
        }
    }

    // Turns the lanes `elements`, which show points and segments, into impostors: constant edge
    // functions, which give the pixel's barycentrics with zero derivatives, and with `normals` the
    // impostor normal at every corner. Out of line, so the triangle path compiles as without them.
    RASTERMINAL_NOINLINE inline void load_elements(
        const FrameInputs &frame, const Batch &batch, uint32_t elements, bool normals, TriangleLanes &t
    ) noexcept
    {
        using Row = std::array<float, LANES>;
        alignas(LANE_ALIGN) Row ndc_x;
        alignas(LANE_ALIGN) Row ndc_y;
        simd::store(ndc_x.data(), batch.px);
        simd::store(ndc_y.data(), batch.py);
        alignas(LANE_ALIGN) std::array<Row, 3> constant{};
        alignas(LANE_ALIGN) std::array<Row, 3> normal{};
        alignas(LANE_ALIGN) std::array<Row, 3> geometric{};
        for (uint32_t rest = elements; rest != 0; rest &= rest - 1)
        {
            const auto l = static_cast<size_t>(std::countr_zero(rest));
            const ShadeInstance &in = *t.in[l];
            if (t.element_of != &in || t.element_index != batch.primitive[l])
            {
                reconstruct::element_of(
                    frame, in.clip_rows, in.element, in.half, in.positions[t.index[0][l]], in.positions[t.index[1][l]],
                    t.element
                );
                t.element_of = &in;
                t.element_index = batch.primitive[l];
            }
            const reconstruct::Element &e = t.element;
            const float px = (ndc_x[l] + 1.0f) / frame.view.ndc_x;
            const float py = (1.0f - ndc_y[l]) / frame.view.ndc_y;
            float b[3] = { 1.0f, 0.0f, 0.0f };
            if (e.kind == ElementKind::Lines)
            {
                const float along = reconstruct::segment_along(e, reconstruct::screen_along(e, px, py));
                b[0] = 1.0f - along;
                b[1] = along;
            }
            float n[3];
            reconstruct::element_normal(frame, e, px, py, n);
            // The geometric normal is the corners' normal as the pixel interpolates it, so flat
            // shading changes nothing.
            const float reciprocal = 1.0f / ((b[0] + b[1]) + b[2]);
            const float w[3] = { b[0] * reciprocal, b[1] * reciprocal, b[2] * reciprocal };
            for (size_t c = 0; c < 3; ++c)
            {
                constant[c][l] = b[c];
                normal[c][l] = n[c];
                geometric[c][l] = ((w[0] * n[c]) + (w[1] * n[c])) + (w[2] * n[c]);
            }
        }
        const m32v on = simd::lanes_of(elements);
        for (size_t k = 0; k < 3; ++k)
        {
            t.edge[k][0] = simd::select(on, f32v(0.0f), t.edge[k][0]);
            t.edge[k][1] = simd::select(on, f32v(0.0f), t.edge[k][1]);
            t.edge[k][2] = simd::select(on, simd::load(constant[k].data()), t.edge[k][2]);
        }
        for (size_t r = 0; normals && r < 3; ++r)
        {
            const f32v n = simd::load(normal[r].data());
            for (f32v &corner : t.normal[r])
            {
                corner = simd::select(on, n, corner);
            }
            t.geometric[r] = simd::select(on, simd::load(geometric[r].data()), t.geometric[r]);
        }
    }

    // Sets every lane up for `batch`, with what `needs` names and the coordinates its program reads.
    RASTERMINAL_NOINLINE inline void
    load_corners(const FrameInputs &frame, const Batch &batch, uint32_t needs, TriangleLanes &t) noexcept
    {
        bool one = true;
        uint32_t elements = 0;
        t.one_material = true;
        for (size_t l = 0; l < LANES; ++l)
        {
            const ShadeInstance &in = frame.scene.instances[batch.instance[l]];
            const uint32_t primitive = batch.primitive[l];
            t.in[l] = &in;
            one = one && t.in[l] == t.in[0];
            t.one_material = t.one_material && in.material == t.in[0]->material;
            if ((primitive & ELEMENT_PRIMITIVE) == 0)
            {
                const uint32_t *index = in.indices + (size_t{ primitive } * 3);
                for (size_t k = 0; k < 3; ++k)
                {
                    t.index[k][l] = index[k];
                }
                continue;
            }
            // Corners 0 and 1 are the element's vertices and corner 2 repeats vertex 1.
            uint32_t ends[2];
            reconstruct::element_vertices(in.element, in.indices, primitive & ~ELEMENT_PRIMITIVE, ends);
            t.index[0][l] = ends[0];
            t.index[1][l] = t.index[2][l] = ends[1];
            elements |= 1U << l;
        }
        f32v corner[3][3];
        for (size_t k = 0; k < 3; ++k)
        {
            simd::load_rows3([&](int l) SIMD_LAMBDA { return &t.in[l]->positions[t.index[k][l]].x; }, corner[k]);
        }
        const f32v sign = load_edges(t, one, corner);
        if ((needs & NEEDS_NORMALS) != 0)
        {
            load_frames(t, one, corner, sign, (needs & NEEDS_TANGENTS) != 0, elements);
        }
        if ((needs & NEEDS_COLORS) != 0)
        {
            load_colors(t);
        }
        if (batch.program != nullptr)
        {
            load_coordinates(t, *batch.program);
        }
        t.instance = simd::loadu(batch.instance);
        t.primitive = simd::loadu(batch.primitive);
        if (elements != 0)
        {
            load_elements(frame, batch, elements, (needs & NEEDS_NORMALS) != 0, t);
            // An impostor's normal differs from pixel to pixel, so the next batch sets the lanes up
            // again.
            t.instance = u32v(NO_GEOMETRY);
        }
    }

    // Makes `t` hold the triangles of `batch`. A pass gives the batches of a program the same `needs`.
    SIMD_INLINE void load(const FrameInputs &frame, const Batch &batch, uint32_t needs, TriangleLanes &t) noexcept
    {
        const m32v same = (simd::loadu(batch.instance) == t.instance) & (simd::loadu(batch.primitive) == t.primitive);
        if (!simd::all(same))
        {
            load_corners(frame, batch, needs, t);
        }
    }

    inline Barycentrics barycentrics(const FrameInputs &frame, const Batch &batch, const TriangleLanes &t) noexcept
    {
        const f32v x[3] = { t.edge[0][0], t.edge[1][0], t.edge[2][0] };
        const f32v y[3] = { t.edge[0][1], t.edge[1][1], t.edge[2][1] };
        const f32v c[3] = { t.edge[0][2], t.edge[1][2], t.edge[2][2] };
        return reconstruct::barycentrics(x, y, c, batch.px, batch.py, frame.view.ndc_x, frame.view.ndc_y);
    }

    // An attribute of three components at the pixels.
    inline real3 interpolate(const Barycentrics &bary, const f32v (&v)[3][3]) noexcept
    {
        return { bary.at(v[0]), bary.at(v[1]), bary.at(v[2]) };
    }

    // `color` times the vertex color.
    inline real3 times_vertex_color(const real3 &color, const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        return t.any_colored ? wide::select(t.colored, color * interpolate(bary, t.color), color) : color;
    }

    inline f32v vertex_alpha(const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        return t.any_colored ? simd::select(t.colored, bary.opacity_at(t.alpha), f32v(1.0f)) : f32v(1.0f);
    }

    // Where the eye's rays meet the surface.
    struct Hit
    {
        real3 position;   // camera-relative
        real3 toward_eye; // unit
    };

    inline Hit hit_at(const FrameInputs &frame, const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        const real3 position = interpolate(bary, t.position);
        return { position, frame.view.orthographic ? broadcast(frame.view.toward_eye) : wide::normalize(-position) };
    }

    // The shading normal before a normal map, unit and toward the viewer's side: the interpolated vertex
    // normal in the lanes `smooth`, else the geometric one (reconstruct::smooth_lanes).
    struct Normals
    {
        real3 unit;
        m32v smooth;
    };

    inline Normals normals_at(const FrameInputs &frame, const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        const real3 geometric = wide::normalize(real3(t.geometric[0], t.geometric[1], t.geometric[2]));
        const real3 interpolated = interpolate(bary, t.normal);
        const f32v squared = wide::dot(interpolated, interpolated);
        const m32v smooth = reconstruct::smooth_lanes(frame.style, squared);
        return { wide::select(smooth, interpolated * wide::rsqrt(squared), geometric), smooth };
    }

    // What the program's normal maps perturb, as wide::normal_mapped takes it, and an anisotropy's direction is
    // stated in; `plain` is the shading normal without a map. Without tangents t and w are 0, and a map gives
    // `plain`.
    struct TangentFrame
    {
        real3 plain;
        real3 n;
        real3 t;
        f32v w;
    };

    // The frame at the pixels, for programs with `needs`. MikkTSpace's per-pixel form reads the
    // interpolated normal and tangent at their lengths in the mesh, so the instance's matrices may turn
    // them but not scale them. Flat shading's frame takes the unit geometric normal.
    inline TangentFrame
    tangent_frame(const Barycentrics &bary, const TriangleLanes &t, const Normals &normals, uint32_t needs) noexcept
    {
        if ((needs & NEEDS_TANGENTS) == 0)
        {
            return { normals.unit, normals.unit, real3(0.0f), f32v(0.0f) };
        }
        const real3 mesh_normal = interpolate(bary, t.mesh_normal);
        const real3 mesh_tangent = interpolate(bary, t.mesh_tangent);
        const real3 turned = interpolate(bary, t.tangent);
        const f32v squared = wide::dot(turned, turned);
        const m32v framed = squared > 0.0f;
        const f32v normal_length =
            simd::select(framed & normals.smooth, simd::sqrt(wide::dot(mesh_normal, mesh_normal)), f32v(1.0f));
        const f32v stretch = simd::sqrt(wide::dot(mesh_tangent, mesh_tangent) / simd::max(squared, f32v(1e-30f)));
        // A triangle's corners can disagree about the handedness, and the bitangent takes its sign alone.
        const f32v w = simd::select(bary.at(t.handedness) < 0.0f, f32v(-1.0f), f32v(1.0f));
        return { normals.unit, normals.unit * normal_length, turned * stretch, w };
    }
} // namespace shading

#endif
