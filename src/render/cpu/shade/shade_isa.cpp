// Opaque shading and the composite of one tile, compiled once per CPU level like raster_isa.cpp;
// kernels_isa.cpp's table exports them. Every per-pixel value is computed LANES at a time from
// that lane's own triangle, so a pixel never depends on its neighbors.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/kernels.h"
#include "src/render/styles.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator> // IWYU pragma: keep
#include <type_traits>
#include <utility> // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/shade_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/texture/sample.h"
#include "src/render/cpu/geometry/reconstruct.h"
#include "src/render/cpu/texture/environment.h"
#include "src/render/cpu/transparency/backdrop.h"
#include "src/render/cpu/post/encode.h"
#include "src/render/cpu/shade/shade_isa.h"

    namespace
    {
        using reconstruct::Barycentrics;
        using reconstruct::channel_of;
        using reconstruct::dot3;
        using reconstruct::sample_slot;
        using simd::f32v;
        using simd::i32v;
        using simd::LANE_ALIGN;
        using simd::LANES;
        using simd::m32v;
        using wide::real3;

        alignas(LANE_ALIGN) constexpr int32_t lane_bit[LANES] = { 1, 2, 4, 8, 16, 32, 64, 128 };

#if defined(__GNUC__) && !defined(__clang__)
#define RASTERMINAL_NOCLONE __attribute__((noclone))
#else
#define RASTERMINAL_NOCLONE
#endif

        // The largest half float: HDR values are clamped to it before any store.
        constexpr float MAX_HALF = 65504.0f;

        // The last point or segment an element lane rebuilt (put_elements), by its lane key.
        struct ElementCache
        {
            uint64_t key = ~uint64_t{ 0 };
            reconstruct::Element element;
            uint32_t vertices[2] = {};
        };

        // One triangle of a draw-instance, set up once for every pixel showing it: vertex
        // attributes in camera-relative world space and the homogeneous edge functions of its
        // clip-space vertices.
        struct Triangle
        {
            float edge[3][3]; // reconstruct::clip_edges
            float position[3][3];
            // Normals point toward the viewer's side of the triangle: a back-facing surface's
            // are flipped here.
            float normal[3][3];
            float geometric[3];
            float color[3][3];
            // Zero for a normal-mapped triangle without tangents: the map leaves the normal as is.
            float tangent[3][3];
            float handedness[3];
            float uv[TEXTURE_SLOTS][3][2];
            // The material's textured_slots: only their coordinates and, for the normal slot, the
            // tangent frame are set up and put into lanes.
            uint32_t used_slots = 0;
            ElementCache element;
        };

        constexpr uint32_t NORMAL_BIT = 1u << slot_index(CoreSlot::Normal);
        constexpr uint32_t BASE_COLOR_BIT = 1u << slot_index(CoreSlot::BaseColor);
        constexpr uint32_t ALL_SLOTS = ~0u;

        void normalize3(float v[3]) noexcept
        {
            const float squared = dot3(v, v);
            const float factor = squared > 0.0f ? 1.0f / std::sqrt(squared) : 0.0f;
            v[0] *= factor;
            v[1] *= factor;
            v[2] *= factor;
        }

        // The tangent frame of a normal-mapped triangle, after setup() wrote its normals with the
        // facing `sign`.
        void tangent_frame(const ShadeInstance &in, const uint32_t *index, float sign, Triangle &t) noexcept
        {
            // With d the determinant's sign, the front face's frame is n_f = d C n (the cofactor
            // normal follows the winding, which a mirror turns to the back), t_f = M t and
            // w_f = d w: under a mirror cross(n_f, t_f) reverses against the mirrored bitangent
            // M b. Shading wants normal_mapped(n_f, t_f, w_f) times the facing f = sign d, and
            // negating all three arguments negates the result, so the frame here is
            // f n_f = sign C n, f t_f = sign d M t and f w_f = sign w.
            const float turn = sign * in.determinant_sign;
            for (size_t k = 0; k < 3; ++k)
            {
                const vec4 &tangent = in.tangents[index[k]];
                t.handedness[k] = sign * tangent.w;
                for (size_t r = 0; r < 3; ++r)
                {
                    t.tangent[k][r] = turn * ((in.rows[r][0] * tangent.x) + (in.rows[r][1] * tangent.y) +
                                              (in.rows[r][2] * tangent.z));
                }
                // Unit vectors at the vertices, as a mesh baked with this transform stores them, so
                // the map's tilt does not depend on the instance's scale.
                normalize3(t.normal[k]);
                normalize3(t.tangent[k]);
            }
        }

        // With the coordinates of the material's textured slots among `slots`. One function for
        // every shading variant and slot set: GCC stops inlining reconstruct::facing_normals and
        // tangent_frame into more than one copy.
        RASTERMINAL_NOCLONE void
        setup(const ShadeInstance &in, uint32_t primitive, uint32_t slots, Triangle &t) noexcept
        {
            const uint32_t *index = in.indices + (size_t{ primitive } * 3);
            const float sign = reconstruct::facing_normals(in, index, t.edge, t.position, t.normal, t.geometric);
            t.used_slots = in.material->textured_slots & slots;
            const bool mapped = (t.used_slots & NORMAL_BIT) != 0;
            if (mapped && in.tangents != nullptr)
            {
                tangent_frame(in, index, sign, t);
            }
            else if (mapped)
            {
                std::memset(t.tangent, 0, sizeof(t.tangent));
                std::memset(t.handedness, 0, sizeof(t.handedness));
            }
            constexpr float unorm16 = 1.0f / 65535.0f;
            for (size_t k = 0; k < 3; ++k)
            {
                if (in.colors == nullptr)
                {
                    t.color[k][0] = t.color[k][1] = t.color[k][2] = 1.0f;
                    continue;
                }
                const prep::Color16 &c = in.colors[index[k]];
                t.color[k][0] = static_cast<float>(c.r) * unorm16;
                t.color[k][1] = static_cast<float>(c.g) * unorm16;
                t.color[k][2] = static_cast<float>(c.b) * unorm16;
            }
            for (uint32_t used = t.used_slots; used != 0; used &= used - 1)
            {
                const auto s = static_cast<size_t>(std::countr_zero(used));
                for (size_t k = 0; k < 3; ++k)
                {
                    const vec2 uv = in.uvs[s] != nullptr ? in.uvs[s][index[k]] : vec2{};
                    t.uv[s][k][0] = uv.x;
                    t.uv[s][k][1] = uv.y;
                }
            }
        }

        // The triangles of a run's pixels, one per lane. Interpolated attributes are
        // indexed [component][vertex][lane], as at() reads them.
        struct Lanes
        {
            alignas(LANE_ALIGN) float edge[3][3][LANES];
            alignas(LANE_ALIGN) float position[3][3][LANES];
            alignas(LANE_ALIGN) float normal[3][3][LANES];
            alignas(LANE_ALIGN) float geometric[3][LANES];
            alignas(LANE_ALIGN) float color[3][3][LANES];
            alignas(LANE_ALIGN) float tangent[3][3][LANES];
            alignas(LANE_ALIGN) float handedness[3][LANES];
            alignas(LANE_ALIGN) float uv[TEXTURE_SLOTS][3][2][LANES];
        };

        // A triangle setup set up, its vertex colors with `Colors`.
        template <bool Colors> void put(Lanes &l, size_t lane, const Triangle &t) noexcept
        {
            for (size_t k = 0; k < 3; ++k)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    l.edge[k][c][lane] = t.edge[k][c];
                    l.position[c][k][lane] = t.position[k][c];
                    l.normal[c][k][lane] = t.normal[k][c];
                    if constexpr (Colors)
                    {
                        l.color[c][k][lane] = t.color[k][c];
                    }
                }
                l.geometric[k][lane] = t.geometric[k];
            }
            // A slot the lane's material does not sample keeps an earlier triangle's finite
            // values (Lanes starts zeroed): only the groups of other materials read it, and
            // their results for this lane are discarded.
            if ((t.used_slots & NORMAL_BIT) != 0)
            {
                for (size_t k = 0; k < 3; ++k)
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        l.tangent[c][k][lane] = t.tangent[k][c];
                    }
                    l.handedness[k][lane] = t.handedness[k];
                }
            }
            for (uint32_t used = t.used_slots; used != 0; used &= used - 1)
            {
                const auto s = static_cast<size_t>(std::countr_zero(used));
                for (size_t k = 0; k < 3; ++k)
                {
                    l.uv[s][k][0][lane] = t.uv[s][k][0];
                    l.uv[s][k][1][lane] = t.uv[s][k][1];
                }
            }
        }

        real3 lanes3(const float (&v)[3][LANES]) noexcept
        {
            return { simd::load(v[0]), simd::load(v[1]), simd::load(v[2]) };
        }

        f32v at(const Barycentrics &bc, const float (&v)[3][LANES]) noexcept
        {
            const f32v vertices[3] = { simd::load(v[0]), simd::load(v[1]), simd::load(v[2]) };
            return bc.at(vertices);
        }

        Barycentrics barycentrics(const Lanes &l, const f32v &px, const f32v &py, float ndc_x, float ndc_y) noexcept
        {
            f32v cx[3];
            f32v cy[3];
            f32v c[3];
            for (size_t k = 0; k < 3; ++k)
            {
                cx[k] = simd::load(l.edge[k][0]);
                cy[k] = simd::load(l.edge[k][1]);
                c[k] = simd::load(l.edge[k][2]);
            }
            return reconstruct::barycentrics(cx, cy, c, px, py, ndc_x, ndc_y);
        }

        texture::Coords
        slot_coords(const ShadeSlot &slot, const Barycentrics &bc, const float (&uv)[3][2][LANES]) noexcept
        {
            const f32v u[3] = { simd::load(uv[0][0]), simd::load(uv[1][0]), simd::load(uv[2][0]) };
            const f32v v[3] = { simd::load(uv[0][1]), simd::load(uv[1][1]), simd::load(uv[2][1]) };
            return reconstruct::slot_coords(slot, bc, u, v);
        }

        // The base color, which unlit materials show: the factor times the base color texture times
        // the vertex color.
        real3 base_color_of(const ShadeMaterial &m, const Barycentrics &bc, const Lanes &l, const float *srgb) noexcept
        {
            real3 color(m.base_color[0], m.base_color[1], m.base_color[2]);
            const ShadeSlot &slot = m.slots[slot_index(CoreSlot::BaseColor)];
            if (slot.texture != nullptr)
            {
                const wide::real4 texel =
                    sample_slot(slot, slot_coords(slot, bc, l.uv[slot_index(CoreSlot::BaseColor)]), true, srgb);
                color = color * real3(texel.x, texel.y, texel.z);
            }
            return color * real3(at(bc, l.color[0]), at(bc, l.color[1]), at(bc, l.color[2]));
        }

        // The surface parameters material evaluation gives each lane.
        struct Surface
        {
            real3 base_color; // the diffuse color of specular-glossiness
            f32v metallic;
            f32v roughness;
            f32v ior;
            real3 emissive;
            real3 f0;       // specular-glossiness only
            real3 normal;   // unit, toward the viewer's side
            f32v occlusion; // the weight of indirect light
        };

        // `n` is the shading normal without a normal map and `frame_normal` the unnormalized one a
        // normal map perturbs.
        Surface evaluate(
            const ShadeMaterial &m,
            const Barycentrics &bc,
            const Lanes &l,
            const float *srgb,
            const real3 &n,
            const real3 &frame_normal
        ) noexcept
        {
            Surface s;
            s.base_color = real3(m.base_color[0], m.base_color[1], m.base_color[2]);
            s.metallic = f32v(m.metallic);
            s.roughness = f32v(m.roughness);
            s.ior = f32v(m.ior);
            s.emissive = real3(m.emissive[0], m.emissive[1], m.emissive[2]);
            s.f0 = real3(m.specular[0], m.specular[1], m.specular[2]);
            s.normal = n;
            s.occlusion = f32v(1.0f);
            const auto slot = [&m](CoreSlot k) -> const ShadeSlot & { return m.slots[slot_index(k)]; };
            const auto uv = [&l](CoreSlot k) -> const float(&)[3][2][LANES] { return l.uv[slot_index(k)]; };
            const auto sampled = [&](CoreSlot k, bool srgb_color) SIMD_LAMBDA
            { return sample_slot(slot(k), slot_coords(slot(k), bc, uv(k)), srgb_color, srgb); };
            if (slot(CoreSlot::BaseColor).texture != nullptr)
            {
                const wide::real4 texel = sampled(CoreSlot::BaseColor, true);
                s.base_color = s.base_color * real3(texel.x, texel.y, texel.z);
            }
            s.base_color = s.base_color * real3(at(bc, l.color[0]), at(bc, l.color[1]), at(bc, l.color[2]));
            if (m.unlit)
            {
                return s;
            }
            const ShadeSlot &metal = slot(CoreSlot::Metallic);
            const ShadeSlot &rough = slot(CoreSlot::Roughness);
            if (m.packed_metallic_roughness)
            {
                const wide::real4 texel = sampled(CoreSlot::Metallic, false);
                s.metallic = s.metallic * channel_of(texel, metal.channel);
                s.roughness = s.roughness * channel_of(texel, rough.channel);
                if (m.packed_occlusion)
                {
                    const ShadeSlot &occlusion = slot(CoreSlot::Occlusion);
                    s.occlusion = wide::occlusion_weight(channel_of(texel, occlusion.channel), f32v(occlusion.scale));
                }
            }
            else
            {
                if (metal.texture != nullptr)
                {
                    s.metallic = s.metallic * channel_of(sampled(CoreSlot::Metallic, false), metal.channel);
                }
                if (rough.texture != nullptr)
                {
                    s.roughness = s.roughness * channel_of(sampled(CoreSlot::Roughness, false), rough.channel);
                }
            }
            if (m.specular_glossiness)
            {
                const ShadeSlot &gloss = slot(CoreSlot::Glossiness);
                f32v glossiness(1.0f);
                if (slot(CoreSlot::Specular).texture != nullptr)
                {
                    const wide::real4 texel = sampled(CoreSlot::Specular, true);
                    s.f0 = s.f0 * real3(texel.x, texel.y, texel.z);
                    glossiness = texel.w;
                }
                if (gloss.texture != nullptr && !m.packed_specular_glossiness)
                {
                    glossiness = channel_of(sampled(CoreSlot::Glossiness, false), gloss.channel);
                }
                // Roughness holds 1 - the glossiness factor; without a texture it stays as it is.
                if (gloss.texture != nullptr)
                {
                    s.roughness = 1.0f - ((1.0f - s.roughness) * glossiness);
                }
            }
            if (slot(CoreSlot::Normal).texture != nullptr)
            {
                const wide::real4 texel = sampled(CoreSlot::Normal, false);
                const real3 tangent(at(bc, l.tangent[0]), at(bc, l.tangent[1]), at(bc, l.tangent[2]));
                s.normal = wide::normal_mapped(
                    frame_normal, tangent, at(bc, l.handedness), real3(texel.x, texel.y, texel.z),
                    f32v(slot(CoreSlot::Normal).scale)
                );
            }
            if (slot(CoreSlot::Occlusion).texture != nullptr && !m.packed_occlusion)
            {
                const ShadeSlot &occlusion = slot(CoreSlot::Occlusion);
                s.occlusion = wide::occlusion_weight(
                    channel_of(sampled(CoreSlot::Occlusion, false), occlusion.channel), f32v(occlusion.scale)
                );
            }
            if (slot(CoreSlot::Emissive).texture != nullptr)
            {
                const wide::real4 texel = sampled(CoreSlot::Emissive, true);
                s.emissive = s.emissive * real3(texel.x, texel.y, texel.z);
            }
            return s;
        }

        // Inlined by force, as put_opacity is: the shading variants bring this file to GCC's
        // inline-unit-growth limit, past which it leaves both out of line in PBR shading.
        RASTERMINAL_ALWAYS_INLINE Surface merge(const m32v &m, const Surface &a, const Surface &b) noexcept
        {
            return { wide::select(m, a.base_color, b.base_color), simd::select(m, a.metallic, b.metallic),
                     simd::select(m, a.roughness, b.roughness),   simd::select(m, a.ior, b.ior),
                     wide::select(m, a.emissive, b.emissive),     wide::select(m, a.f0, b.f0),
                     wide::select(m, a.normal, b.normal),         simd::select(m, a.occlusion, b.occlusion) };
        }

        real3 broadcast(const float v[3]) noexcept
        {
            return { f32v(v[0]), f32v(v[1]), f32v(v[2]) };
        }

        // What the layers' surface hooks give the lanes beside Surface, which only the shade run
        // with transmission reads.
        struct SurfaceLayers
        {
            f32v diffuse_weight; // the share of the diffuse lobe the layers left
            f32v transmission;
            // The volume behind the surface: its thickness in mesh units, its attenuation distance
            // (0 for infinity) and color, and the world length of the refracted ray through it.
            f32v thickness;
            f32v attenuation_distance;
            real3 attenuation_color;
            f32v path;
        };

        // The values that leave the surface as it is. Not member initializers: GCC would compile the
        // constructor they generate without the level's instructions.
        SurfaceLayers no_layers() noexcept
        {
            return { .diffuse_weight = 1.0f,
                     .transmission = 0.0f,
                     .thickness = 0.0f,
                     .attenuation_distance = 0.0f,
                     .attenuation_color = real3(1.0f),
                     .path = 0.0f };
        }

        SurfaceLayers merge(const m32v &m, const SurfaceLayers &a, const SurfaceLayers &b) noexcept
        {
            return { simd::select(m, a.diffuse_weight, b.diffuse_weight),
                     simd::select(m, a.transmission, b.transmission),
                     simd::select(m, a.thickness, b.thickness),
                     simd::select(m, a.attenuation_distance, b.attenuation_distance),
                     wide::select(m, a.attenuation_color, b.attenuation_color),
                     simd::select(m, a.path, b.path) };
        }

#include "src/render/cpu/shade/layers.h"

        // The material models among a run's lit lanes: the lanes of `Both` that take
        // specular-glossiness are in `glossy`.
        enum class Model : uint8_t
        {
            MetallicRoughness,
            SpecularGlossiness,
            Both,
        };

        struct Models
        {
            Model model = Model::MetallicRoughness;
            m32v glossy;
        };

        real3 diffuse_albedo(const Models &models, const Surface &s) noexcept
        {
            if (models.model == Model::MetallicRoughness)
            {
                return s.base_color * (1.0f - s.metallic);
            }
            const real3 glossy = wide::specular_glossiness_diffuse(s.base_color, s.f0);
            if (models.model == Model::SpecularGlossiness)
            {
                return glossy;
            }
            return wide::select(models.glossy, glossy, s.base_color * (1.0f - s.metallic));
        }

        // A shadow map face's matrix rows and texel scale (ShadeShadowMap) in the lanes.
        struct FaceRows
        {
            f32v m[4][4];
            f32v texel_scale;
        };

        // The map's first face in every lane.
        FaceRows face_rows(const ShadeShadowMap &map) noexcept
        {
            FaceRows out;
            for (size_t r = 0; r < 4; ++r)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    out.m[r][c] = f32v(map.matrix[(4 * r) + c]);
                }
            }
            out.texel_scale = f32v(map.texel_scale[0]);
            return out;
        }

        // Each lane's own face of a cube map.
        FaceRows face_rows(const ShadeShadowMap &map, const i32v &face) noexcept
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
            out.texel_scale = simd::gather(map.texel_scale, face);
            return out;
        }

        f32v clip_row(const FaceRows &rows, size_t r, const real3 &q) noexcept
        {
            return (rows.m[r][0] * q.x) + (rows.m[r][1] * q.y) + (rows.m[r][2] * q.z) + rows.m[r][3];
        }

        // The cube face, in +X -X +Y -Y +Z -Z order, of the direction `d` from the light: the
        // axis of the largest magnitude, x before y before z on ties, and its sign, + for 0.
        i32v cube_face(const real3 &d) noexcept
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
        f32v map_depth(const FaceRows &rows, const real3 &q, bool orthographic) noexcept
        {
            const f32v z = clip_row(rows, 2, q);
            return wide::saturate(orthographic ? z : z / clip_row(rows, 3, q));
        }

        // The filtered visibility of `map` at the lanes' receivers: `p` camera-relative, `n` the
        // unit normal before normal mapping, `n_dot_l` its dot product with the unit direction
        // toward the light. Every lane reads its 4x4 footprint by gathers; texels outside the map
        // read the cleared depth 0, which compares lit.
        f32v shadow_visibility(
            const ShadeFrame &f, const ShadeShadowMap &map, const real3 &p, const real3 &n, const f32v &n_dot_l
        ) noexcept
        {
            const bool orthographic = map.kind == frame::ShadowMapKind::Orthographic;
            const bool cube = map.kind == frame::ShadowMapKind::Cube;
            const real3 q = p + broadcast(f.eye_from_anchor);
            const real3 light = broadcast(map.light_anchor);
            FaceRows rows = cube ? face_rows(map, cube_face(q - light)) : face_rows(map);
            const f32v texel_world = orthographic ? rows.texel_scale : clip_row(rows, 3, q) * rows.texel_scale;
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
            const f32v receiver = z + wide::shadow_depth_bias(n_dot_l, texel_depth);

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
                    const f32v texel = simd::select(
                        inside_x.at(i) & inside_y, simd::gather(map.depth, row + column.at(i)), f32v(0.0f)
                    );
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

        // The unit direction toward a punctual light and its falloff at `p`.
        struct Incident
        {
            real3 l;
            f32v falloff;
        };

        Incident incident(const ShadeLight &light, const real3 &p) noexcept
        {
            const real3 travel = broadcast(light.direction);
            Incident out{ -travel, f32v(1.0f) };
            if (light.type == frame::LightType::Directional)
            {
                return out;
            }
            const real3 to_light = broadcast(light.position) - p;
            const f32v distance = wide::length(to_light);
            out.l = to_light / simd::max(distance, f32v(1e-20f));
            if (light.has_attenuation)
            {
                out.falloff = wide::attenuation_falloff(distance, broadcast(light.attenuation));
            }
            else
            {
                out.falloff = wide::decay_falloff(distance, simd::u32v(light.decay));
            }
            out.falloff = out.falloff * wide::range_window(distance, f32v(light.range));
            if (light.type == frame::LightType::Spot)
            {
                out.falloff = out.falloff *
                              wide::spot_cone(wide::dot(travel, -out.l), f32v(light.cos_outer), f32v(light.cos_inner));
            }
            return out;
        }

        // The transmissive lanes of a run: what the surface hooks gave every lane, the layers of
        // the lanes' materials, the lanes whose materials have transmission, and where the
        // refracted ray leaves the volume behind them, camera-relative.
        struct Transmitted
        {
            SurfaceLayers layers = no_layers();
            uint32_t layer_mask = 0;
            m32v lanes;
            real3 exit;
        };

        // The light `t`'s lanes let through from `light`, whose unit direction from the surface is
        // `l` and whose radiance there is `incoming`, 0 on the other lanes. Point and spot lights
        // shine through from the volume's far side; directional ones are at infinity, where the
        // shift is nothing.
        real3 transmitted(
            const ShadeLight &light,
            const real3 &l,
            const Surface &s,
            const real3 &v,
            const Transmitted &t,
            const real3 &incoming
        ) noexcept
        {
            real3 shifted = l;
            if (light.type != frame::LightType::Directional)
            {
                const real3 to_light = broadcast(light.position) - t.exit;
                const f32v length2 = wide::dot(to_light, to_light);
                shifted = wide::select(length2 > 0.0f, to_light * wide::rsqrt(length2), l);
            }
            const real3 through = LayerRows::lobe<ALL_LAYERS>(t.layer_mask, s, t.layers, v, shifted, incoming);
            return wide::select(t.lanes, through, real3(0.0f));
        }

        // The frame's punctual lights, each light with a shadow map scaled by its visibility at `p`
        // from `surface_normal`, the normal before normal mapping. Ambient lights light the diffuse
        // albedo; they are indirect light, so the surface's occlusion weights them as it weights
        // image light. With `Transmission` the diffuse lobes take `t`'s weights and its lanes the
        // lobe hooks.
        template <bool Transmission>
        real3 direct_light(
            const ShadeFrame &f,
            const Surface &s,
            const Models &models,
            const real3 &v,
            const real3 &p,
            const real3 &surface_normal,
            const f32v &n_dot_v,
            [[maybe_unused]] const Transmitted *t
        ) noexcept
        {
            const real3 &n = s.normal;
            real3 sum(0.0f);
            real3 ambient(0.0f);
            bool ambient_lit = false;
            for (size_t i = 0; i < f.light_count; ++i)
            {
                const ShadeLight &light = f.lights[i];
                const real3 radiance = broadcast(light.radiance);
                if (light.type == frame::LightType::Ambient)
                {
                    ambient = ambient + radiance;
                    ambient_lit = true;
                    continue;
                }
                const Incident in = incident(light, p);
                const real3 &l = in.l;
                const f32v &falloff = in.falloff;
                const real3 h = wide::normalize(l + v);
                const f32v n_dot_l = wide::saturate(wide::dot(n, l));
                const f32v n_dot_h = wide::saturate(wide::dot(n, h));
                const f32v v_dot_h = wide::saturate(wide::dot(v, h));
                real3 reflected;
                if (models.model != Model::SpecularGlossiness)
                {
                    f32v diffuse_weight(1.0f);
                    if constexpr (Transmission)
                    {
                        diffuse_weight = t->layers.diffuse_weight;
                    }
                    reflected = wide::brdf_direct(
                        s.base_color, s.metallic, s.roughness, s.ior, n_dot_l, n_dot_v, n_dot_h, v_dot_h, diffuse_weight
                    );
                }
                if (models.model != Model::MetallicRoughness)
                {
                    const real3 glossy =
                        wide::brdf_direct_specular(s.base_color, s.f0, s.roughness, n_dot_l, n_dot_v, n_dot_h, v_dot_h);
                    reflected = models.model == Model::Both ? wide::select(models.glossy, glossy, reflected) : glossy;
                }
                if (light.shadow_map == scene::NONE)
                {
                    sum = sum + (reflected * radiance * falloff);
                    if constexpr (Transmission)
                    {
                        sum = sum + transmitted(light, in.l, s, v, *t, radiance * falloff);
                    }
                    continue;
                }
                // Lanes facing away from the light are in their own shadow, and lanes it does not
                // reach take no light from it either way.
                const f32v facing = wide::dot(surface_normal, l);
                if constexpr (Transmission)
                {
                    // Transmission's receiver faces the light, from whichever side it is on.
                    const m32v &through = t->lanes;
                    const real3 toward = wide::select(through & (facing < 0.0f), -surface_normal, surface_normal);
                    const m32v reached = (falloff > 0.0f) & (through | (facing > 0.0f));
                    f32v visibility(0.0f);
                    if (simd::any(reached))
                    {
                        const f32v toward_facing = simd::select(through, simd::abs(facing), facing);
                        visibility = simd::select(
                            reached, shadow_visibility(f, f.shadow_maps[light.shadow_map], p, toward, toward_facing),
                            f32v(0.0f)
                        );
                    }
                    sum = sum + (reflected * radiance * falloff * simd::select(facing > 0.0f, visibility, f32v(0.0f)));
                    sum = sum + transmitted(light, in.l, s, v, *t, radiance * falloff * visibility);
                }
                else
                {
                    const m32v reached = (facing > 0.0f) & (falloff > 0.0f);
                    f32v visibility(0.0f);
                    if (simd::any(reached))
                    {
                        visibility = simd::select(
                            reached, shadow_visibility(f, f.shadow_maps[light.shadow_map], p, surface_normal, facing),
                            f32v(0.0f)
                        );
                    }
                    sum = sum + (reflected * radiance * falloff * visibility);
                }
            }
            if (ambient_lit)
            {
                if constexpr (Transmission)
                {
                    sum = sum + (ambient * diffuse_albedo(models, s) * (t->layers.diffuse_weight * s.occlusion));
                }
                else
                {
                    sum = sum + (ambient * diffuse_albedo(models, s) * s.occlusion);
                }
            }
            return sum;
        }

        real3 rotate(const float rows[3][3], const real3 &d) noexcept
        {
            return { (d.x * rows[0][0]) + (d.y * rows[0][1]) + (d.z * rows[0][2]),
                     (d.x * rows[1][0]) + (d.y * rows[1][1]) + (d.z * rows[1][2]),
                     (d.x * rows[2][0]) + (d.y * rows[2][1]) + (d.z * rows[2][2]) };
        }

        wide::Sh9 sh9(const float (&coefficients)[9][3]) noexcept
        {
            return { broadcast(coefficients[0]), broadcast(coefficients[1]), broadcast(coefficients[2]),
                     broadcast(coefficients[3]), broadcast(coefficients[4]), broadcast(coefficients[5]),
                     broadcast(coefficients[6]), broadcast(coefficients[7]), broadcast(coefficients[8]) };
        }

        // Split-sum specular and SH diffuse from the frame's environment, weighted by the surface's
        // occlusion. With the derived light's map, the diffuse term is the ambient part's plus the
        // light's part times its visibility at `p` from `surface_normal`, the normal before normal
        // mapping. With `Transmission` the diffuse lobe takes `t`'s weights.
        template <bool Transmission>
        real3 image_light(
            const ShadeFrame &f,
            const Surface &s,
            const Models &models,
            const real3 &v,
            const real3 &p,
            const real3 &surface_normal,
            const f32v &n_dot_v,
            [[maybe_unused]] const Transmitted *t
        ) noexcept
        {
            const ShadeEnvironment &env = *f.environment;
            const real3 &n = s.normal;
            // The roughness alpha_of clamps to, which the table and the cube are read at.
            const f32v roughness = simd::max(s.roughness, f32v(0.03f));
            const real3 reflected = (n * (2.0f * wide::dot(n, v))) - v;
            constexpr auto last_level = static_cast<float>(prep::SPECULAR_LEVELS - 1);
            const real3 prefiltered =
                environment::sample_cube(env, rotate(f.environment_rows, reflected), roughness * last_level);
            f32v scale;
            f32v bias;
            environment::brdf_lookup(f.brdf_table, f.brdf_size, n_dot_v, roughness, scale, bias);
            const real3 turned = rotate(f.environment_rows, n);
            real3 irradiance = wide::sh_irradiance(sh9(env.sh), turned);
            if (f.derived_map != scene::NONE)
            {
                const ShadeShadowMap &map = f.shadow_maps[f.derived_map];
                const f32v facing = wide::dot(surface_normal, -broadcast(map.travel));
                irradiance = wide::split_irradiance(
                    irradiance, wide::sh_irradiance(sh9(env.ambient), turned),
                    shadow_visibility(f, map, p, surface_normal, facing)
                );
            }
            const f32v intensity(f.environment_intensity);
            real3 light;
            if (models.model != Model::SpecularGlossiness)
            {
                f32v diffuse_weight(1.0f);
                if constexpr (Transmission)
                {
                    diffuse_weight = t->layers.diffuse_weight;
                }
                light = wide::ibl_radiance(
                    s.base_color, s.metallic, roughness, s.ior, n_dot_v, scale, bias, prefiltered * intensity,
                    irradiance * intensity, diffuse_weight
                );
            }
            if (models.model != Model::MetallicRoughness)
            {
                const real3 glossy = wide::ibl_radiance_specular(
                    s.base_color, s.f0, roughness, n_dot_v, scale, bias, prefiltered * intensity, irradiance * intensity
                );
                light = models.model == Model::Both ? wide::select(models.glossy, glossy, light) : glossy;
            }
            return light * s.occlusion;
        }

        m32v lanes_of(uint32_t bits) noexcept
        {
            return (i32v(static_cast<int32_t>(bits)) & simd::load(lane_bit)) != 0;
        }

        // The lanes to shade: each lane's ids, LANES entries from `instance` and `primitive`, its
        // pixel center in NDC, and its ambient occlusion as LANES final codes, or null where AO is
        // off or for transparent fragments, which take visibility 1.
        struct Run
        {
            f32v px;
            f32v py;
            const uint32_t *instance = nullptr;
            const uint32_t *primitive = nullptr;
            const uint8_t *ao = nullptr;
        };

        // A run of covered pixels in row y from render pixel x0 on, whose ids start at `offset`.
        Run row_run(const ShadeFrame &f, const TileJob &tile, size_t offset, uint32_t x0, uint32_t y) noexcept
        {
            return { .px = reconstruct::center_x(simd::lane_indices() + static_cast<int32_t>(x0), f.ndc_x),
                     .py = f32v(reconstruct::center_y(y, f.ndc_y)),
                     .instance = tile.instance + offset,
                     .primitive = tile.primitive + offset,
                     .ao = tile.ao != nullptr ? tile.ao + offset : nullptr };
        }

        // The visibility of LANES final AO codes.
        f32v ao_of(const uint8_t *codes) noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> wide{};
            for (size_t l = 0; l < wide.size(); ++l)
            {
                wide[l] = codes[l];
            }
            return simd::to_f32(simd::load(wide.data())) / 255.0f;
        }

        // What transparent fragments shade beyond a covered pixel: per lane, its triangle's
        // opacity coordinates and color alpha at the vertices, as reconstruct::opacity reads them.
        struct OpacityLanes
        {
            alignas(LANE_ALIGN) float u[3][LANES];
            alignas(LANE_ALIGN) float v[3][LANES];
            alignas(LANE_ALIGN) float alpha[3][LANES];
        };

        // Triangle `primitive` of `in` into lane `lane`, with the defaults of set_up_mask in
        // raster_isa.cpp for a primitive without the coordinates or colors.
        RASTERMINAL_ALWAYS_INLINE void
        put_opacity(OpacityLanes &o, size_t lane, const ShadeInstance &in, uint32_t primitive) noexcept
        {
            const uint32_t *index = in.indices + (size_t{ primitive } * 3);
            constexpr float unorm16 = 1.0f / 65535.0f;
            for (size_t k = 0; k < 3; ++k)
            {
                const vec2 uv = in.opacity_uvs != nullptr ? in.opacity_uvs[index[k]] : vec2{};
                o.u[k][lane] = uv.x;
                o.v[k][lane] = uv.y;
                o.alpha[k][lane] = in.colors != nullptr ? static_cast<float>(in.colors[index[k]].a) * unorm16 : 1.0f;
            }
        }

        f32v opacity_of(const ShadeMaterial &m, const Barycentrics &bc, const OpacityLanes &o) noexcept
        {
            const f32v u[3] = { simd::load(o.u[0]), simd::load(o.u[1]), simd::load(o.u[2]) };
            const f32v v[3] = { simd::load(o.v[0]), simd::load(o.v[1]), simd::load(o.v[2]) };
            const f32v alpha[3] = { simd::load(o.alpha[0]), simd::load(o.alpha[1]), simd::load(o.alpha[2]) };
            return reconstruct::opacity(m, bc, u, v, alpha);
        }

        // What a run of transparent fragments asks of shade_run besides radiance: the lanes that
        // take their unlit base color (multiply), where their triangles' opacity inputs are kept,
        // and where their resolved opacity goes. In scenes with transmission, also the lanes of
        // transmission fragments and where their background weight, screen offset in render
        // pixels and blur roughness go; other lanes get 0. Empty for opaque pixels.
        struct FragmentOutputs
        {
            uint32_t base_only = 0;
            OpacityLanes *lanes = nullptr;
            f32v *opacity = nullptr;
            uint32_t transmissive = 0;
            real3 *weight = nullptr;
            wide::real2 *offset = nullptr;
            f32v *blur = nullptr;
        };

        // The render-pixel position of homogeneous 2D clip point (x, y, w), y down.
        wide::real2 pixel_of(const real3 &c, float width, float height) noexcept
        {
            return { (((c.x / c.z) * 0.5f) + 0.5f) * width, (0.5f - ((c.y / c.z) * 0.5f)) * height };
        }

        // The render-pixel offset from camera-relative point `p` to `p + ray` on screen, kept
        // within twice the render's larger side. It is 0 where the end's clip w is not above a
        // thousandth of the start's, so the end never projects from at or behind the eye.
        wide::real2 refraction_offset(const ShadeFrame &f, const real3 &p, const real3 &ray) noexcept
        {
            const auto clip = [&f](const real3 &q) SIMD_LAMBDA
            {
                const auto row = [&q](const float(&r)[4]) SIMD_LAMBDA
                { return (q.x * r[0]) + (q.y * r[1]) + (q.z * r[2]) + r[3]; };
                return real3(row(f.clip_rows[0]), row(f.clip_rows[1]), row(f.clip_rows[2]));
            };
            const real3 entry = clip(p);
            const real3 exit = clip(p + ray);
            const auto width = static_cast<float>(f.width);
            const auto height = static_cast<float>(f.height);
            const f32v limit(2.0f * std::max(width, height));
            const wide::real2 a = pixel_of(entry, width, height);
            const wide::real2 b = pixel_of(exit, width, height);
            const m32v ahead = exit.z > (entry.z * 1e-3f);
            return { simd::select(ahead, wide::clamp(b.x - a.x, -limit, limit), f32v(0.0f)),
                     simd::select(ahead, wide::clamp(b.y - a.y, -limit, limit), f32v(0.0f)) };
        }

        // Per lane, the rows of its draw-instance's cofactor matrix and its determinant, which
        // world_thickness reads.
        struct InstanceFrames
        {
            real3 cofactor[3];
            f32v determinant;
        };

        InstanceFrames instance_frames(const ShadeFrame &f, const std::array<uint64_t, LANES> &lane_keys) noexcept
        {
            alignas(LANE_ALIGN) float rows[3][3][LANES];
            alignas(LANE_ALIGN) float determinant[LANES];
            for (size_t i = 0; i < LANES; ++i)
            {
                const ShadeInstance &in = f.instances[lane_keys[i] >> 32U];
                for (size_t r = 0; r < 3; ++r)
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        rows[r][c][i] = in.normal_rows[r][c];
                    }
                }
                // The first row against the cofactor matrix's first, cross(row 1, row 2).
                determinant[i] = ((in.rows[0][0] * in.normal_rows[0][0]) + (in.rows[0][1] * in.normal_rows[0][1])) +
                                 (in.rows[0][2] * in.normal_rows[0][2]);
            }
            return { { lanes3(rows[0]), lanes3(rows[1]), lanes3(rows[2]) }, simd::load(determinant) };
        }

        // Puts the point or segment of each `elements` lane of `run`, whose keys are `keys`, into
        // `lanes` as an impostor: constant edge functions, which give the pixel's barycentrics with
        // zero derivatives, and the impostor normal at every corner, and with `attributes` the
        // vertices' positions and colors and the coordinates of the `slots` its material samples.
        // Corners 0 and 1 are the element's vertices and corner 2 repeats vertex 1. The lane's key
        // keeps the element's index without ELEMENT_PRIMITIVE, so the next run's pixel sets the
        // lane up again. Out of line, so the triangle loops compile as they do without elements.
        RASTERMINAL_NOINLINE void put_elements(
            const ShadeFrame &f,
            const Run &run,
            uint32_t elements,
            const std::array<uint64_t, LANES> &keys,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            ElementCache &cache,
            uint32_t slots,
            bool attributes
        ) noexcept
        {
            alignas(LANE_ALIGN) std::array<float, LANES> ndc_x{};
            alignas(LANE_ALIGN) std::array<float, LANES> ndc_y{};
            simd::store(ndc_x.data(), run.px);
            simd::store(ndc_y.data(), run.py);
            constexpr float unorm16 = 1.0f / 65535.0f;
            for (; elements != 0; elements &= elements - 1)
            {
                const auto i = static_cast<size_t>(std::countr_zero(elements));
                const uint64_t key = keys[i];
                const ShadeInstance &in = f.instances[key >> 32U];
                if (cache.key != key)
                {
                    reconstruct::element_vertices(
                        in.element, in.indices, static_cast<uint32_t>(key) & ~ELEMENT_PRIMITIVE, cache.vertices
                    );
                    reconstruct::element_of(
                        f, in.clip_rows, in.element, in.half, in.positions[cache.vertices[0]],
                        in.positions[cache.vertices[1]], cache.element
                    );
                    cache.key = key;
                }
                const reconstruct::Element &e = cache.element;
                const float px = (ndc_x[i] + 1.0f) / f.ndc_x;
                const float py = (1.0f - ndc_y[i]) / f.ndc_y;
                float b[3] = { 1.0f, 0.0f, 0.0f };
                if (e.kind == ElementKind::Lines)
                {
                    const float t = reconstruct::segment_along(e, reconstruct::screen_along(e, px, py));
                    b[0] = 1.0f - t;
                    b[1] = t;
                }
                float n[3];
                reconstruct::element_normal(f, e, px, py, n);
                // The geometric normal is the corners' normal interpolated as barycentrics() and at()
                // compute it, so flat shading changes nothing.
                const float reciprocal = 1.0f / ((b[0] + b[1]) + b[2]);
                const float w[3] = { b[0] * reciprocal, b[1] * reciprocal, b[2] * reciprocal };
                for (size_t c = 0; c < 3; ++c)
                {
                    lanes.geometric[c][i] = ((w[0] * n[c]) + (w[1] * n[c])) + (w[2] * n[c]);
                }
                const uint32_t corner[3] = { cache.vertices[0], cache.vertices[1], cache.vertices[1] };
                for (size_t k = 0; k < 3; ++k)
                {
                    lanes.edge[k][0][i] = 0.0f;
                    lanes.edge[k][1][i] = 0.0f;
                    lanes.edge[k][2][i] = b[k];
                    for (size_t c = 0; c < 3; ++c)
                    {
                        lanes.normal[c][k][i] = n[c];
                    }
                    if (!attributes)
                    {
                        continue;
                    }
                    const vec3 &p = in.positions[corner[k]];
                    for (size_t r = 0; r < 3; ++r)
                    {
                        lanes.position[r][k][i] = reconstruct::affine(in.rows[r], p);
                        lanes.color[r][k][i] = in.colors != nullptr ? static_cast<float>(
                                                                          r == 0   ? in.colors[corner[k]].r
                                                                          : r == 1 ? in.colors[corner[k]].g
                                                                                   : in.colors[corner[k]].b
                                                                      ) * unorm16
                                                                    : 1.0f;
                        lanes.tangent[r][k][i] = 0.0f;
                    }
                    lanes.handedness[k][i] = 0.0f;
                    for (uint32_t used = in.material->textured_slots & slots; used != 0; used &= used - 1)
                    {
                        const auto s = static_cast<size_t>(std::countr_zero(used));
                        const vec2 uv = in.uvs[s] != nullptr ? in.uvs[s][corner[k]] : vec2{};
                        lanes.uv[s][k][0][i] = uv.x;
                        lanes.uv[s][k][1][i] = uv.y;
                    }
                }
                lane_keys[i] = key & ~uint64_t{ ELEMENT_PRIMITIVE };
            }
        }

        // Puts the triangle of each lane of `run` into `lanes`, and its material into `materials`:
        // lanes without geometry repeat the first covered lane, so every lane holds a finite
        // triangle. Only lanes whose triangle changed are set up, as setup does for `Slots`, and
        // for transparent fragments their opacity inputs go to `opacity`. Afterwards `lane_keys`
        // holds each lane's (instance, primitive) key. Inlined by force, so that each shading
        // variant compiles it into its own loop.
        template <uint32_t Slots, bool Colors>
        RASTERMINAL_ALWAYS_INLINE void load_lanes(
            const ShadeFrame &f,
            const Run &run,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            Triangle &cached,
            uint64_t &cached_key,
            OpacityLanes *opacity,
            std::array<const ShadeMaterial *, LANES> &materials
        ) noexcept
        {
            std::array<uint64_t, LANES> keys{};
            uint32_t changed = 0;
            uint32_t elements = 0;
            for (size_t i = 0; i < LANES; ++i)
            {
                const size_t from = (covered & (1u << i)) != 0 ? i : static_cast<size_t>(std::countr_zero(covered));
                const uint32_t instance = run.instance[from];
                const uint32_t primitive = run.primitive[from];
                keys[i] = (uint64_t{ instance } << 32U) | primitive;
                materials[i] = f.instances[instance].material;
                if (lane_keys[i] == keys[i])
                {
                    continue;
                }
                if ((primitive & ELEMENT_PRIMITIVE) != 0)
                {
                    elements |= 1u << i;
                    continue;
                }
                changed |= 1u << i;
                // Every vertex attribute setup() reads, so that the cache misses of the run's
                // triangles overlap instead of each setup waiting on its own.
                const ShadeInstance &in = f.instances[instance];
                const uint32_t *index = in.indices + (size_t{ primitive } * 3);
                for (size_t k = 0; k < 3; ++k)
                {
                    __builtin_prefetch(in.positions + index[k]);
                    if (in.normals != nullptr)
                    {
                        __builtin_prefetch(in.normals + index[k]);
                    }
                    if (Colors && in.colors != nullptr)
                    {
                        __builtin_prefetch(in.colors + index[k]);
                    }
                    if ((Slots & NORMAL_BIT) != 0 && in.tangents != nullptr)
                    {
                        __builtin_prefetch(in.tangents + index[k]);
                    }
                    for (uint32_t used = in.material->textured_slots & Slots; used != 0; used &= used - 1)
                    {
                        const vec2 *uvs = in.uvs[static_cast<size_t>(std::countr_zero(used))];
                        if (uvs != nullptr)
                        {
                            __builtin_prefetch(uvs + index[k]);
                        }
                    }
                }
            }
            for (; changed != 0; changed &= changed - 1)
            {
                const auto i = static_cast<size_t>(std::countr_zero(changed));
                const uint64_t key = keys[i];
                if (key != cached_key)
                {
                    setup(f.instances[key >> 32U], static_cast<uint32_t>(key), Slots, cached);
                    cached_key = key;
                }
                put<Colors>(lanes, i, cached);
                if (opacity != nullptr)
                {
                    put_opacity(*opacity, i, f.instances[key >> 32U], static_cast<uint32_t>(key));
                }
                lane_keys[i] = key;
            }
            if (elements != 0)
            {
                put_elements(f, run, elements, keys, lanes, lane_keys, cached.element, Slots, true);
            }
        }

        // The shading normal without a normal map, unit and toward the viewer's side, and the
        // unnormalized normal a normal map perturbs: the interpolated vertex normal, or the
        // geometric one with flat shading or where the interpolated one cancels to 0. Inlined by
        // force: GCC keeps it out of line, which passes the result through memory.
        struct Normals
        {
            real3 unit;
            real3 mesh;
        };

        template <bool Flat>
        RASTERMINAL_ALWAYS_INLINE Normals normals_of(const Lanes &lanes, const Barycentrics &bc) noexcept
        {
            const real3 geometric = wide::normalize(lanes3(lanes.geometric));
            if constexpr (Flat)
            {
                return { geometric, geometric };
            }
            else
            {
                const real3 interpolated(at(bc, lanes.normal[0]), at(bc, lanes.normal[1]), at(bc, lanes.normal[2]));
                const f32v squared = wide::dot(interpolated, interpolated);
                const m32v smooth = squared > 0.0f;
                return { wide::select(smooth, interpolated * wide::rsqrt(squared), geometric),
                         wide::select(smooth, interpolated, geometric) };
            }
        }

        // The PBR radiance of the covered lanes of `run`. `Compiled` is the set of layers whose hooks
        // the run has compiled in (layers.h). Transparent fragments shade through the
        // instantiations opaque pixels take, choosing their extra work at run time, unless the
        // scene has transmission: more instantiations that opaque tiles take made GCC inline less
        // of the shading shade_tile calls, which slowed opaque scenes.
        template <uint32_t Compiled, bool Flat>
        real3 shade_run(
            const ShadeFrame &f,
            const Run &run,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            Triangle &cached,
            uint64_t &cached_key,
            const FragmentOutputs &out
        ) noexcept
        {
            constexpr bool transmission = (Compiled & TRANSMISSION_LAYERS) != 0;
            std::array<const ShadeMaterial *, LANES> materials{};
            load_lanes<ALL_SLOTS, true>(f, run, covered, lanes, lane_keys, cached, cached_key, out.lanes, materials);

            const Barycentrics bc = barycentrics(lanes, run.px, run.py, f.ndc_x, f.ndc_y);
            const LayerInputs in{ &bc, &lanes, f.srgb_table };

            const real3 p(at(bc, lanes.position[0]), at(bc, lanes.position[1]), at(bc, lanes.position[2]));
            const Normals normals = normals_of<Flat>(lanes, bc);
            const real3 &n = normals.unit;
            const real3 &frame_normal = normals.mesh;

            // Each distinct material evaluates for all lanes and keeps its own.
            Surface surface{};
            uint32_t glossy = 0;
            uint32_t unlit = 0;
            std::array<const ShadeMaterial *, LANES> group_material{};
            std::array<uint32_t, LANES> group_lanes{};
            size_t groups = 0;
            // The transmission instantiation's surface hooks: the lanes whose materials have
            // transmission, and those with volume too.
            Transmitted through;
            through.layers = no_layers();
            uint32_t transmissive = 0;
            uint32_t volumes = 0;
            uint32_t pending = covered;
            while (pending != 0)
            {
                const ShadeMaterial *m = materials[static_cast<size_t>(std::countr_zero(pending))];
                uint32_t group = 0;
                for (uint32_t i = 0; i < LANES; ++i)
                {
                    group |= materials[i] == m ? (pending & (1u << i)) : 0u;
                }
                const Surface s = evaluate(*m, bc, lanes, f.srgb_table, n, frame_normal);
                surface = group == covered ? s : merge(lanes_of(group), s, surface);
                glossy |= m->specular_glossiness ? group : 0u;
                unlit |= m->unlit ? group : 0u;
                if (transmission && (m->layer_mask & TRANSMISSION_LAYER) != 0 && !m->unlit)
                {
                    SurfaceLayers hooked = no_layers();
                    LayerRows::surface<Compiled>(*m, in, hooked);
                    through.layers = group == covered ? hooked : merge(lanes_of(group), hooked, through.layers);
                    through.layer_mask |= m->layer_mask;
                    transmissive |= group;
                    volumes |= (m->layer_mask & VOLUME_LAYER) != 0 ? group : 0u;
                }
                if (out.lanes != nullptr)
                {
                    const f32v opacity = opacity_of(*m, bc, *out.lanes);
                    *out.opacity = group == covered ? opacity : simd::select(lanes_of(group), opacity, *out.opacity);
                }
                group_material[groups] = m;
                group_lanes[groups] = group;
                ++groups;
                pending &= ~group;
            }
            unlit |= out.base_only;
            if (unlit == covered)
            {
                return surface.base_color;
            }
            if (run.ao != nullptr)
            {
                // The smaller, not the product: an occlusion map and ambient occlusion find the same
                // creases, and both would darken them twice.
                surface.occlusion = simd::min(surface.occlusion, ao_of(run.ao));
            }

            const real3 v = f.orthographic ? broadcast(f.toward_eye) : wide::normalize(-p);
            const f32v n_dot_v = wide::clamp(wide::dot(surface.normal, v), 1e-4f, 1.0f);
            Models models;
            const uint32_t lit = covered & ~unlit;
            if ((glossy & lit) != 0)
            {
                models.model = (glossy & lit) == lit ? Model::SpecularGlossiness : Model::Both;
                models.glossy = lanes_of(glossy);
            }
            real3 radiance;
            if (transmission && transmissive != 0)
            {
                through.lanes = lanes_of(transmissive);
                // The refracted ray through the volume to its far side; 0 on thin surfaces.
                real3 ray(0.0f);
                if (volumes != 0)
                {
                    const InstanceFrames frames = instance_frames(f, lane_keys);
                    const real3 d = wide::refraction_direction(surface.normal, v, surface.ior);
                    through.layers.path = simd::select(
                        lanes_of(volumes),
                        wide::world_thickness(
                            through.layers.thickness, frames.cofactor[0], frames.cofactor[1], frames.cofactor[2],
                            frames.determinant, d
                        ),
                        f32v(0.0f)
                    );
                    ray = d * through.layers.path;
                }
                through.exit = p + ray;
                radiance = surface.emissive + direct_light<true>(f, surface, models, v, p, n, n_dot_v, &through);
                if (f.image_light)
                {
                    radiance = radiance + image_light<true>(f, surface, models, v, p, n, n_dot_v, &through);
                }
                if (out.weight != nullptr)
                {
                    // The background's weight through the surface, read from the BRDF table
                    // with or without image light.
                    const f32v clamped = simd::max(surface.roughness, f32v(0.03f));
                    f32v scale;
                    f32v bias;
                    environment::brdf_lookup(f.brdf_table, f.brdf_size, n_dot_v, clamped, scale, bias);
                    const real3 tint = surface.base_color * wide::volume_attenuation(
                                                                through.layers.attenuation_color,
                                                                through.layers.attenuation_distance, through.layers.path
                                                            );
                    const f32v remainder = wide::dielectric_remainder(clamped, surface.ior, n_dot_v, scale, bias);
                    const real3 weight = wide::saturate(
                        tint * ((1.0f - surface.metallic) * through.layers.transmission * remainder * surface.occlusion)
                    );
                    const wide::real2 offset = refraction_offset(f, p, ray);
                    *out.weight = wide::select(through.lanes, weight, real3(0.0f));
                    out.offset->x = simd::select(through.lanes, offset.x, f32v(0.0f));
                    out.offset->y = simd::select(through.lanes, offset.y, f32v(0.0f));
                    *out.blur = simd::select(
                        through.lanes, wide::apply_ior_to_roughness(surface.roughness, surface.ior), f32v(0.0f)
                    );
                }
            }
            else
            {
                radiance = surface.emissive + direct_light<false>(f, surface, models, v, p, n, n_dot_v, nullptr);
                if (f.image_light)
                {
                    radiance = radiance + image_light<false>(f, surface, models, v, p, n, n_dot_v, nullptr);
                }
            }
            if constexpr (Compiled != 0)
            {
                for (size_t g = 0; g < groups; ++g)
                {
                    const ShadeMaterial &m = *group_material[g];
                    if ((m.layer_mask & Compiled) != 0 && !m.unlit)
                    {
                        const real3 hooked = LayerRows::result<Compiled>(m, in, radiance);
                        radiance = group_lanes[g] == covered ? hooked
                                                             : wide::select(lanes_of(group_lanes[g]), hooked, radiance);
                    }
                }
            }
            // Unlit materials take their base color, unlit by anything.
            return unlit == 0 ? radiance : wide::select(lanes_of(unlit), surface.base_color, radiance);
        }

        // The matcap texels (ShadeFrame::matcap) at `uv` with Vulkan's bilinear filter and clamped
        // edges: texel (i, j) has its center at ((i + 0.5) / MATCAP_SIZE, (j + 0.5) / MATCAP_SIZE).
        wide::real2 matcap_at(const float *matcap, const wide::real2 &uv) noexcept
        {
            constexpr auto size = static_cast<float>(MATCAP_SIZE);
            constexpr auto last = static_cast<int32_t>(MATCAP_SIZE - 1);
            // Clamped to one texel beyond the image so the integer conversion cannot overflow; unit
            // normals read inside it.
            const f32v x = simd::min(simd::max((uv.x * size) - 0.5f, f32v(-1.0f)), f32v(size));
            const f32v y = simd::min(simd::max((uv.y * size) - 0.5f, f32v(-1.0f)), f32v(size));
            const f32v floor_x = simd::floor(x);
            const f32v floor_y = simd::floor(y);
            const f32v fx = x - floor_x;
            const f32v fy = y - floor_y;
            const i32v i = simd::trunc_to_i32(floor_x);
            const i32v j = simd::trunc_to_i32(floor_y);
            const auto held = [](const i32v &v) SIMD_LAMBDA { return simd::min(simd::max(v, i32v(0)), i32v(last)); };
            const i32v x0 = held(i) * 2;
            const i32v x1 = held(i + 1) * 2;
            const i32v row0 = held(j) * static_cast<int32_t>(MATCAP_SIZE * 2);
            const i32v row1 = held(j + 1) * static_cast<int32_t>(MATCAP_SIZE * 2);
            const auto channel = [&](int32_t c) SIMD_LAMBDA
            {
                const f32v top =
                    (simd::gather(matcap, row0 + x0 + c) * (1.0f - fx)) + (simd::gather(matcap, row0 + x1 + c) * fx);
                const f32v bottom =
                    (simd::gather(matcap, row1 + x0 + c) * (1.0f - fx)) + (simd::gather(matcap, row1 + x1 + c) * fx);
                return (top * (1.0f - fy)) + (bottom * fy);
            };
            return { channel(0), channel(1) };
        }

        // The Solid albedo of the lanes whose keys are `lane_keys` (ShadeFrame::solid_colors).
        real3 solid_albedo(const ShadeFrame &f, const std::array<uint64_t, LANES> &lane_keys) noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> first{};
            for (size_t i = 0; i < first.size(); ++i)
            {
                first[i] = static_cast<int32_t>(lane_keys[i] >> 32U) * 3;
            }
            const i32v color = simd::load(first.data());
            return { simd::gather(f.solid_colors, color), simd::gather(f.solid_colors, color + 1),
                     simd::gather(f.solid_colors, color + 2) };
        }

        // The Solid radiance of the lanes load_lanes put into `lanes`, their albedo from
        // ShadeFrame::solid_colors. Inlined by force, as normals_of is.
        template <ShadeStyle Style, bool Flat>
        RASTERMINAL_ALWAYS_INLINE real3 solid_radiance(
            const ShadeFrame &f,
            const Run &run,
            const Lanes &lanes,
            const Barycentrics &bc,
            const std::array<uint64_t, LANES> &lane_keys
        ) noexcept
        {
            const real3 n = normals_of<Flat>(lanes, bc).unit;
            const real3 albedo = solid_albedo(f, lane_keys);
            wide::real2 t;
            if constexpr (Style == ShadeStyle::SolidStudio)
            {
                const real3 p(at(bc, lanes.position[0]), at(bc, lanes.position[1]), at(bc, lanes.position[2]));
                const real3 v = f.orthographic ? broadcast(f.toward_eye) : wide::normalize(-p);
                const f32v ao = run.ao != nullptr ? ao_of(run.ao) : f32v(1.0f);
                t = wide::studio_terms(
                    n, v, broadcast(f.rig[0]), broadcast(f.rig[1]), broadcast(f.rig[2]), broadcast(f.rig[3]), ao
                );
            }
            else
            {
                static_assert(Style == ShadeStyle::SolidMatcap);
                t = matcap_at(f.matcap, wide::matcap_uv(rotate(f.view_rows, n)));
            }
            return (albedo * t.x) + real3(t.y, t.y, t.y);
        }

        // The radiance of the covered lanes of `run` in the Solid and Unlit styles, which read only
        // the normal, the albedo and AO, or the base color. Transparent fragments (`Fragments`)
        // also take their opacity, and multiply lanes their base color. Transmission fragments
        // show the style's color over the background tinted by the albedo the style shows,
        // unrefracted: (1 - t) times the color, and t times that albedo as the background's weight,
        // white unless it is the material's.
        template <ShadeStyle Style, bool Flat, bool Fragments>
        real3 shade_styled(
            const ShadeFrame &f,
            const Run &run,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            Triangle &cached,
            uint64_t &cached_key,
            const FragmentOutputs &out
        ) noexcept
        {
            constexpr bool unlit = Style == ShadeStyle::Unlit;
            constexpr bool base = unlit || Fragments;
            constexpr uint32_t transmission_bit = 1u << slot_index(LayerSlot::Transmission);
            std::array<const ShadeMaterial *, LANES> materials{};
            load_lanes<base ? BASE_COLOR_BIT | (Fragments ? transmission_bit : 0u) : 0u, base>(
                f, run, covered, lanes, lane_keys, cached, cached_key, Fragments ? out.lanes : nullptr, materials
            );
            const Barycentrics bc = barycentrics(lanes, run.px, run.py, f.ndc_x, f.ndc_y);
            real3 color(0.0f);
            if constexpr (!unlit)
            {
                color = solid_radiance<Style, Flat>(f, run, lanes, bc, lane_keys);
            }
            if constexpr (base)
            {
                const uint32_t based = unlit ? covered : out.base_only & covered;
                for (uint32_t pending = covered; pending != 0;)
                {
                    const ShadeMaterial *m = materials[static_cast<size_t>(std::countr_zero(pending))];
                    uint32_t group = 0;
                    for (uint32_t i = 0; i < LANES; ++i)
                    {
                        group |= materials[i] == m ? (pending & (1u << i)) : 0u;
                    }
                    if constexpr (Fragments)
                    {
                        const f32v opacity = opacity_of(*m, bc, *out.lanes);
                        *out.opacity =
                            group == covered ? opacity : simd::select(lanes_of(group), opacity, *out.opacity);
                    }
                    const uint32_t taken = group & based;
                    real3 b(0.0f);
                    if (taken != 0)
                    {
                        b = base_color_of(*m, bc, lanes, f.srgb_table);
                        color = taken == covered ? b : wide::select(lanes_of(taken), b, color);
                    }
                    if constexpr (Fragments)
                    {
                        const uint32_t through = group & out.transmissive;
                        if (out.weight != nullptr && through != 0 && (m->layer_mask & TRANSMISSION_LAYER) != 0)
                        {
                            const f32v t = TransmissionHooks::factor(*m, { &bc, &lanes, f.srgb_table });
                            real3 albedo(1.0f);
                            if constexpr (unlit)
                            {
                                albedo = b;
                            }
                            else if (f.material_colors)
                            {
                                albedo = solid_albedo(f, lane_keys);
                            }
                            const m32v on = lanes_of(through);
                            *out.weight = wide::select(on, albedo * t, *out.weight);
                            color = wide::select(on, color * (1.0f - t), color);
                        }
                    }
                    pending &= ~group;
                }
            }
            return color;
        }

        // The material groups among the `covered` lanes of `materials`: calls `each(m, group)` once
        // per distinct material with the lanes that show it.
        template <class Each>
        RASTERMINAL_ALWAYS_INLINE void for_material_groups(
            const std::array<const ShadeMaterial *, LANES> &materials, uint32_t covered, Each each
        ) noexcept
        {
            for (uint32_t pending = covered; pending != 0;)
            {
                const ShadeMaterial *m = materials[static_cast<size_t>(std::countr_zero(pending))];
                uint32_t group = 0;
                for (uint32_t i = 0; i < LANES; ++i)
                {
                    group |= materials[i] == m ? (pending & (1u << i)) : 0u;
                }
                each(*m, group);
                pending &= ~group;
            }
        }

        // The edge functions of each lane's triangle, for the passes that read no other part of
        // the triangle: lanes without geometry repeat the first covered lane, and only
        // lanes whose triangle changed are set up, as in load_lanes.
        void load_edges(
            const ShadeFrame &f,
            const Run &run,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            ElementCache &elements_seen
        ) noexcept
        {
            std::array<uint64_t, LANES> keys{};
            uint32_t elements = 0;
            for (size_t i = 0; i < LANES; ++i)
            {
                const size_t from = (covered & (1u << i)) != 0 ? i : static_cast<size_t>(std::countr_zero(covered));
                const uint32_t instance = run.instance[from];
                const uint32_t primitive = run.primitive[from];
                const uint64_t key = (uint64_t{ instance } << 32U) | primitive;
                keys[i] = key;
                if (lane_keys[i] == key)
                {
                    continue;
                }
                if ((primitive & ELEMENT_PRIMITIVE) != 0)
                {
                    elements |= 1u << i;
                    continue;
                }
                const ShadeInstance &in = f.instances[instance];
                float edge[3][3];
                reconstruct::clip_edges(in, in.indices + (size_t{ primitive } * 3), edge);
                for (size_t k = 0; k < 3; ++k)
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        lanes.edge[k][c][i] = edge[k][c];
                    }
                }
                lane_keys[i] = key;
            }
            if (elements != 0)
            {
                put_elements(f, run, elements, keys, lanes, lane_keys, elements_seen, 0, false);
            }
        }

        // The display color of inspection view `View` at the covered lanes of `run`, a linear
        // value: every view's case is here. The base color and the normal are the ones PBR
        // evaluates, through its out-of-line evaluate: views that inlined their own texture reads
        // and triangle setup pushed GCC past its inline-unit-growth limit, which left parts of PBR
        // shading out of line. Inlined by force, as normals_of is.
        template <frame::Inspect View, bool Flat>
        RASTERMINAL_ALWAYS_INLINE real3 view_color(
            const ShadeFrame &f,
            const Run &run,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, LANES> &lane_keys,
            Triangle &cached,
            uint64_t &cached_key
        ) noexcept
        {
            real3 color(0.0f);
            if constexpr (View == frame::Inspect::UvChecker)
            {
                load_edges(f, run, covered, lanes, lane_keys, cached.element);
                const Barycentrics bc = barycentrics(lanes, run.px, run.py, f.ndc_x, f.ndc_y);
                alignas(LANE_ALIGN) float u[3][LANES] = {};
                alignas(LANE_ALIGN) float v[3][LANES] = {};
                uint32_t mapped = 0;
                for (size_t i = 0; i < LANES; ++i)
                {
                    const ShadeInstance &in = f.instances[lane_keys[i] >> 32U];
                    if (in.uv0 == nullptr)
                    {
                        continue;
                    }
                    mapped |= 1u << i;
                    const auto primitive = static_cast<uint32_t>(lane_keys[i]);
                    uint32_t corner[3] = {};
                    if (in.element == ElementKind::Triangles)
                    {
                        std::copy_n(in.indices + (size_t{ primitive } * 3), 3, corner);
                    }
                    else
                    {
                        uint32_t ends[2];
                        reconstruct::element_vertices(in.element, in.indices, primitive, ends);
                        corner[0] = ends[0];
                        corner[1] = corner[2] = ends[1];
                    }
                    for (size_t k = 0; k < 3; ++k)
                    {
                        u[k][i] = in.uv0[corner[k]].x;
                        v[k][i] = in.uv0[corner[k]].y;
                    }
                }
                f32v u_at(0.0f);
                f32v v_at(0.0f);
                f32v du_dx(0.0f);
                f32v du_dy(0.0f);
                f32v dv_dx(0.0f);
                f32v dv_dy(0.0f);
                for (size_t k = 0; k < 3; ++k)
                {
                    const f32v uk = simd::load(u[k]);
                    const f32v vk = simd::load(v[k]);
                    u_at = u_at + (bc.b[k] * uk);
                    v_at = v_at + (bc.b[k] * vk);
                    du_dx = du_dx + (bc.dx[k] * uk);
                    du_dy = du_dy + (bc.dy[k] * uk);
                    dv_dx = dv_dx + (bc.dx[k] * vk);
                    dv_dy = dv_dy + (bc.dy[k] * vk);
                }
                const real3 checker = wide::uv_checker_color(
                    u_at, v_at, simd::max(simd::abs(du_dx), simd::abs(du_dy)),
                    simd::max(simd::abs(dv_dx), simd::abs(dv_dy))
                );
                // sRGB 0.5 gray where the primitive has no UV set 0.
                color = wide::select(lanes_of(mapped), checker, real3(0.214041f));
            }
            else
            {
                constexpr bool base = View == frame::Inspect::BaseColor;
                static_assert(base || View == frame::Inspect::Normals);
                std::array<const ShadeMaterial *, LANES> materials{};
                load_lanes<ALL_SLOTS, true>(f, run, covered, lanes, lane_keys, cached, cached_key, nullptr, materials);
                const Barycentrics bc = barycentrics(lanes, run.px, run.py, f.ndc_x, f.ndc_y);
                // The base color reads no normal.
                Normals normals{ real3(0.0f), real3(0.0f) };
                if constexpr (!base)
                {
                    normals = normals_of<Flat>(lanes, bc);
                }
                for_material_groups(
                    materials, covered,
                    [&](const ShadeMaterial &m, uint32_t group) SIMD_LAMBDA
                    {
                        const Surface s = evaluate(m, bc, lanes, f.srgb_table, normals.unit, normals.mesh);
                        const real3 c = base ? s.base_color : wide::normal_view_color(s.normal);
                        color = group == covered ? c : wide::select(lanes_of(group), c, color);
                    }
                );
            }
            return color;
        }

        // The overlay of the `drawn` lanes of `run`, composited with `over` from (0, 0) and stored
        // into TileRadiance::overlay's planes at `offset`: the inspection view's colors `view` at
        // full coverage when not null, then the back-face highlight on back-facing lanes and edges
        // as the frame has them. Other lanes get (0, 0). `lanes` holds the edge functions of the
        // run's triangles, whose keys are in `lane_keys`. Out of line, so every variant shares one
        // copy.
        RASTERMINAL_NOINLINE void put_overlay(
            const ShadeFrame &f,
            const Run &run,
            uint32_t drawn,
            const Lanes &lanes,
            const std::array<uint64_t, LANES> &lane_keys,
            const real3 *view,
            float *overlay,
            size_t offset
        ) noexcept
        {
            real3 c(0.0f);
            f32v a(0.0f);
            if (view != nullptr)
            {
                c = *view;
                a = f32v(1.0f);
            }
            if (f.highlight || f.edges)
            {
                alignas(LANE_ALIGN) std::array<float, LANES> winding{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> masks{};
                for (size_t i = 0; i < LANES; ++i)
                {
                    const ShadeInstance &in = f.instances[lane_keys[i] >> 32U];
                    winding[i] = in.winding;
                    masks[i] = in.edge_masks != nullptr ? in.edge_masks[static_cast<uint32_t>(lane_keys[i])] : 0;
                }
                if (f.highlight)
                {
                    // The edge functions' sum at the pixel center has the sign of the clip-space
                    // determinant (reconstruct::clip_edges) wherever the triangle is visible, so
                    // it tells the screen winding.
                    f32v sum(0.0f);
                    for (const auto &edge : lanes.edge)
                    {
                        sum =
                            sum + (simd::load(edge[0]) * run.px) + (simd::load(edge[1]) * run.py) + simd::load(edge[2]);
                    }
                    const m32v back = (sum * simd::load(winding.data())) < 0.0f;
                    const f32v coverage(wide::BACK_FACE_COVERAGE);
                    const real3 tint =
                        real3(wide::BACK_FACE_TINT_R, wide::BACK_FACE_TINT_G, wide::BACK_FACE_TINT_B) * coverage;
                    c = wide::select(back, tint + (c * (1.0f - coverage)), c);
                    a = simd::select(back, coverage + (a * (1.0f - coverage)), a);
                }
                if (f.edges)
                {
                    const Barycentrics bc = barycentrics(lanes, run.px, run.py, f.ndc_x, f.ndc_y);
                    const i32v mask = simd::load(masks.data());
                    const f32v half(f.edge_half_width);
                    f32v e(0.0f);
                    for (size_t i = 0; i < 3; ++i)
                    {
                        // Edge i runs from corner i to corner i + 1, where corner i + 2's
                        // barycentric is 0.
                        const size_t k = (i + 2) % 3;
                        const f32v coverage =
                            wide::line_coverage(wide::edge_distance(bc.b[k], bc.dx[k], bc.dy[k]), half);
                        e = simd::select((mask & static_cast<int32_t>(1u << i)) != 0, simd::max(e, coverage), e);
                    }
                    c = (broadcast(f.edge_color) * e) + (c * (1.0f - e));
                    a = e + (a * (1.0f - e));
                }
            }
            const m32v on = lanes_of(drawn);
            simd::storeu(overlay + offset, simd::select(on, c.x, f32v(0.0f)));
            simd::storeu(overlay + TILE_PIXELS + offset, simd::select(on, c.y, f32v(0.0f)));
            simd::storeu(overlay + (size_t{ 2 } * TILE_PIXELS) + offset, simd::select(on, c.z, f32v(0.0f)));
            simd::storeu(overlay + (size_t{ 3 } * TILE_PIXELS) + offset, simd::select(on, a, f32v(0.0f)));
        }

        // An overlay of (0, 0) for the run at `offset`.
        void clear_overlay(float *overlay, size_t offset) noexcept
        {
            for (size_t plane = 0; plane < 4; ++plane)
            {
                simd::storeu(overlay + (plane * TILE_PIXELS) + offset, f32v(0.0f));
            }
        }

        // The ground catcher's transmittance 1 - s at the run at render pixel (x0, y), whose ids
        // start at `offset`: every light and the environment weigh in with the luminance of their
        // irradiance on the plane, and ambient occlusion `ao` darkens the indirect share.
        f32v ground_transmittance(
            const ShadeFrame &f, const TileJob &tile, size_t offset, uint32_t x0, uint32_t y, const f32v &ao
        ) noexcept
        {
            const ShadeInstance &ground = *f.ground;
            float edge[2][3][3];
            reconstruct::clip_edges(ground, ground.indices, edge[0]);
            reconstruct::clip_edges(ground, ground.indices + 3, edge[1]);
            const m32v second = simd::loadu(tile.primitive + offset) == simd::u32v(1);
            f32v cx[3];
            f32v cy[3];
            f32v c[3];
            real3 corner[3];
            for (size_t k = 0; k < 3; ++k)
            {
                cx[k] = simd::select(second, f32v(edge[1][k][0]), f32v(edge[0][k][0]));
                cy[k] = simd::select(second, f32v(edge[1][k][1]), f32v(edge[0][k][1]));
                c[k] = simd::select(second, f32v(edge[1][k][2]), f32v(edge[0][k][2]));
                const vec3 &a = ground.positions[ground.indices[k]];
                const vec3 &b = ground.positions[ground.indices[3 + k]];
                corner[k] = wide::select(second, real3(b.x, b.y, b.z), real3(a.x, a.y, a.z));
            }
            const f32v px = reconstruct::center_x(simd::lane_indices() + static_cast<int32_t>(x0), f.ndc_x);
            const f32v py(reconstruct::center_y(y, f.ndc_y));
            const Barycentrics bc = reconstruct::barycentrics(cx, cy, c, px, py, f.ndc_x, f.ndc_y);
            const real3 p = (corner[0] * bc.b[0]) + (corner[1] * bc.b[1]) + (corner[2] * bc.b[2]);
            const real3 up(0.0f, 1.0f, 0.0f);
            f32v indirect(0.0f);
            f32v direct(0.0f);
            f32v total(0.0f);
            if (f.environment != nullptr)
            {
                const real3 turned = rotate(f.environment_rows, up);
                const f32v intensity(f.environment_intensity);
                const f32v full = wide::ground_weight(wide::sh_irradiance(sh9(f.environment->sh), turned)) * intensity;
                indirect = full;
                total = full;
                if (f.derived_map != scene::NONE)
                {
                    const ShadeShadowMap &map = f.shadow_maps[f.derived_map];
                    const f32v ambient =
                        wide::ground_weight(wide::sh_irradiance(sh9(f.environment->ambient), turned)) * intensity;
                    const f32v facing(-map.travel[1]);
                    indirect = ambient + ((full - ambient) * shadow_visibility(f, map, p, up, facing));
                }
            }
            for (size_t i = 0; i < f.light_count; ++i)
            {
                const ShadeLight &light = f.lights[i];
                if (light.type == frame::LightType::Ambient)
                {
                    // Shading lights the diffuse albedo by an ambient light's radiance itself, as a
                    // Lambertian surface is lit by PI times that irradiance.
                    const f32v weight = wide::ground_weight(broadcast(light.radiance) * wide::PI);
                    indirect = indirect + weight;
                    total = total + weight;
                    continue;
                }
                const Incident in = incident(light, p);
                const f32v facing = in.l.y;
                const f32v weight =
                    wide::ground_weight(broadcast(light.radiance) * (in.falloff * simd::max(facing, f32v(0.0f))));
                if (!simd::any(weight != 0.0f))
                {
                    continue;
                }
                f32v visibility(1.0f);
                if (light.shadow_map != scene::NONE)
                {
                    visibility = shadow_visibility(f, f.shadow_maps[light.shadow_map], p, up, facing);
                }
                direct = direct + (weight * visibility);
                total = total + weight;
            }
            return 1.0f - wide::ground_shadow(ao, indirect, direct, total);
        }

        // Whether the tile's pixels show a material with a layer of OPAQUE_LAYERS, without a look
        // at the pixels when the frame's materials have none.
        bool tile_layered(const ShadeFrame &f, const TileJob &tile, uint32_t rows) noexcept
        {
            if ((f.layer_mask & OPAQUE_LAYERS) == 0)
            {
                return false;
            }
            uint32_t last = NO_GEOMETRY;
            for (size_t i = 0; i < size_t{ rows } * TILE_SIZE; ++i)
            {
                const uint32_t instance = tile.instance[i];
                if (instance != last && instance != NO_GEOMETRY && instance != GROUND_INSTANCE)
                {
                    last = instance;
                    if ((f.instances[instance].material->layer_mask & OPAQUE_LAYERS) != 0)
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        // A display color and alpha codes to RGBA8 pixels, for a render at the output size, or to
        // FXAA's encoded words with Output::encoded, which only opaque frames composite directly.
        // With Output::noise, the color channels of the run at x0 in row y take the texels under
        // them; x0 is a multiple of LANES, so the run's texels are adjacent.
        i32v encode(const Output &o, uint32_t x0, uint32_t y, const real3 &display, const i32v &alpha) noexcept
        {
            if (o.encoded != nullptr)
            {
                return post::encoded_word(o, display);
            }
            if (o.noise == nullptr)
            {
                return post::pack(
                    post::encode_unorm8(o.encode_table, display.x), post::encode_unorm8(o.encode_table, display.y),
                    post::encode_unorm8(o.encode_table, display.z), alpha
                );
            }
            const i32v texels = simd::loadu(o.noise + (size_t{ y % NOISE_SIZE } * NOISE_SIZE) + (x0 % NOISE_SIZE));
            const auto channel = [&](const f32v &value, int shift) SIMD_LAMBDA
            { return simd::trunc_to_i32(wide::encode_unorm8_dithered(value, post::noise_channel(texels, shift))); };
            return post::pack(channel(display.x, 0), channel(display.y, 8), channel(display.z, 16), alpha);
        }

        real3 tone_map(frame::ToneMapper mapper, const real3 &c) noexcept
        {
            switch (mapper)
            {
            case frame::ToneMapper::KhronosNeutral:
            {
                // The first steps of wide::tonemap_khronos_neutral, operation for operation: lanes
                // whose peak stays below the compression start take the offset color, so a run
                // where every lane does skips the compressed branch and its divisions.
                const f32v x = simd::min(c.x, simd::min(c.y, c.z));
                const f32v offset = simd::select(x < 0.08f, x - (6.25f * x * x), f32v(0.04f));
                const real3 shifted = c - offset;
                const f32v peak = simd::max(shifted.x, simd::max(shifted.y, shifted.z));
                if (simd::all(peak < wide::NEUTRAL_START_COMPRESSION))
                {
                    return shifted;
                }
                return wide::tonemap_khronos_neutral(c);
            }
            case frame::ToneMapper::Agx:
                return wide::tonemap_agx(c);
            case frame::ToneMapper::Aces:
                return wide::tonemap_aces(c);
            case frame::ToneMapper::None:
                break;
            }
            return wide::tonemap_none(c);
        }

        // shade_tile in one shading variant, inlined by force into the function that runs it:
        // GCC keeps a function this large out of line even where it has one caller.
        template <ShadeStyle Style, bool Flat>
        RASTERMINAL_ALWAYS_INLINE void
        shade_rows(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
        {
            const uint32_t end_y = tile.y + TILE_SIZE < frame.height ? TILE_SIZE : frame.height - tile.y;
            // The triangle each lane of `lanes` holds and the last one set up, by (instance,
            // primitive) key; no pixel has the all-ones key.
            Lanes lanes{};
            std::array<uint64_t, LANES> lane_keys{};
            lane_keys.fill(~uint64_t{ 0 });
            Triangle cached{};
            uint64_t cached_key = ~uint64_t{ 0 };
            // A PBR tile without layered materials runs the instantiation without hooks.
            [[maybe_unused]] const bool layered = Style == ShadeStyle::Pbr && tile_layered(frame, tile, end_y);
            for (uint32_t row = 0; row < end_y; ++row)
            {
                for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
                {
                    const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                    const simd::u32v ids = simd::loadu(tile.instance + offset);
                    const m32v hit = ids != simd::u32v(NO_GEOMETRY);
                    const uint32_t covered = simd::bitmask(hit);
                    // composite_tile reads no radiance for a run without geometry.
                    if (covered == 0)
                    {
                        continue;
                    }
                    const m32v on_ground = ids == simd::u32v(GROUND_INSTANCE);
                    const uint32_t ground = frame.ground != nullptr ? simd::bitmask(on_ground) : 0u;
                    const uint32_t drawn = covered & ~ground;
                    real3 l(0.0f);
                    if (drawn != 0)
                    {
                        const Run run = row_run(frame, tile, offset, tile.x + column, tile.y + row);
                        if constexpr (Style == ShadeStyle::Pbr)
                        {
                            l = layered
                                    ? shade_run<OPAQUE_LAYERS, Flat>(
                                          frame, run, drawn, lanes, lane_keys, cached, cached_key, {}
                                      )
                                    : shade_run<0, Flat>(frame, run, drawn, lanes, lane_keys, cached, cached_key, {});
                        }
                        else
                        {
                            l = shade_styled<Style, Flat, false>(
                                frame, run, drawn, lanes, lane_keys, cached, cached_key, {}
                            );
                        }
                        // NaN becomes 0 before the clamp to the half range.
                        l = wide::select(hit, wide::min(wide::max(l, 0.0f), MAX_HALF), real3(0.0f));
                    }
                    f32v t = simd::select(hit, f32v(0.0f), f32v(1.0f));
                    if (ground != 0)
                    {
                        // The catcher writes no radiance.
                        l = wide::select(on_ground, real3(0.0f), l);
                        const f32v ao = tile.ao != nullptr ? ao_of(tile.ao + offset) : f32v(1.0f);
                        t = simd::select(
                            on_ground, ground_transmittance(frame, tile, offset, tile.x + column, tile.y + row, ao), t
                        );
                    }
                    simd::storeu(radiance.r + offset, l.x);
                    simd::storeu(radiance.g + offset, l.y);
                    simd::storeu(radiance.b + offset, l.z);
                    simd::storeu(radiance.tr + offset, t);
                }
            }
        }

        // An 8-bit code of `x` in [0, 1], as the GPU rounds it: NaN gives 0.
        uint8_t unorm8_of(float x) noexcept
        {
            const float clamped = x > 0.0f ? std::min(x, 1.0f) : 0.0f;
            return static_cast<uint8_t>(std::floor((clamped * 255.0f) + 0.5f));
        }

        // The half float nearest `x`, ties to even, for values within the half range; NaN gives 0.
        uint16_t half_of(float x) noexcept
        {
            if (!(std::abs(x) <= 65504.0f))
            {
                return 0;
            }
            const auto bits = std::bit_cast<uint32_t>(x);
            const auto sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
            uint32_t magnitude = bits & 0x7FFFFFFFU;
            if (magnitude < 0x38800000U)
            {
                // Below the smallest normal half, 2^-14: adding 0.5 lines the float's mantissa up
                // with the half's subnormal steps of 2^-24, and the addition rounds to even.
                const float shifted = std::bit_cast<float>(magnitude) + 0.5f;
                return static_cast<uint16_t>(sign | (std::bit_cast<uint32_t>(shifted) - 0x3F000000U));
            }
            // Rebias the exponent and round the 13 dropped mantissa bits to even.
            const uint32_t odd = (magnitude >> 13U) & 1U;
            magnitude += 0xC8000FFFU + odd;
            return static_cast<uint16_t>(sign | (magnitude >> 13U));
        }

        // shade_fragments in one shading variant, inlined by force as shade_rows is. Transmission
        // fragments store their coverage as an 8-bit code, and in scenes with transmission the PBR
        // style shades with every layer's hooks.
        template <ShadeStyle Style, bool Flat>
        RASTERMINAL_ALWAYS_INLINE void
        shade_fragment_runs(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept
        {
            Lanes lanes{};
            std::array<uint64_t, LANES> lane_keys{};
            lane_keys.fill(~uint64_t{ 0 });
            Triangle cached{};
            uint64_t cached_key = ~uint64_t{ 0 };
            OpacityLanes opacity_lanes{};
            const bool transmission = arena.extras != nullptr;
            const size_t count = arena.count;
            for (size_t first = 0; first < count; first += LANES)
            {
                const size_t lanes_used = count - first < LANES ? count - first : LANES;
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> instance{};
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> primitive{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> x{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> y{};
                FragmentOutputs out{ .lanes = &opacity_lanes };
                for (size_t l = 0; l < lanes_used; ++l)
                {
                    const Fragment &fragment = arena.fragments[first + l];
                    instance[l] = fragment.instance;
                    primitive[l] = fragment.primitive & PRIMITIVE_INDEX;
                    x[l] = static_cast<int32_t>(tile.x + (fragment.pixel % TILE_SIZE));
                    y[l] = static_cast<int32_t>(tile.y + (fragment.pixel / TILE_SIZE));
                    const auto mode = static_cast<prep::BlendMode>(fragment.primitive >> BLEND_MODE_SHIFT);
                    out.base_only |= mode == prep::BlendMode::Multiply ? 1u << l : 0u;
                    out.transmissive |= mode == prep::BlendMode::Transmission ? 1u << l : 0u;
                }
                // NDC y as reconstruct::center_y computes it, per lane.
                const Run run{ .px = reconstruct::center_x(simd::load(x.data()), frame.ndc_x),
                               .py = 1.0f - ((simd::to_f32(simd::load(y.data())) + 0.5f) * frame.ndc_y),
                               .instance = instance.data(),
                               .primitive = primitive.data() };
                const uint32_t covered = (1u << lanes_used) - 1;
                f32v opacity(0.0f);
                out.opacity = &opacity;
                real3 weight(0.0f);
                wide::real2 offset{ f32v(0.0f), f32v(0.0f) };
                f32v blur(0.0f);
                if (transmission)
                {
                    out.weight = &weight;
                    out.offset = &offset;
                    out.blur = &blur;
                }
                real3 color(0.0f);
                if constexpr (Style == ShadeStyle::Pbr)
                {
                    // Hooks that test each material's own mask, so one instantiation serves frames
                    // with and without those layers.
                    color = transmission ? shade_run<ALL_LAYERS, Flat>(
                                               frame, run, covered, lanes, lane_keys, cached, cached_key, out
                                           )
                                         : shade_run<OPAQUE_LAYERS, Flat>(
                                               frame, run, covered, lanes, lane_keys, cached, cached_key, out
                                           );
                }
                else
                {
                    color =
                        shade_styled<Style, Flat, true>(frame, run, covered, lanes, lane_keys, cached, cached_key, out);
                }
                // NaN becomes 0 before the clamp to the half range, as for opaque pixels.
                color = wide::min(wide::max(color, 0.0f), MAX_HALF);
                alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 4> channels{};
                simd::store(channels[0].data(), color.x);
                simd::store(channels[1].data(), color.y);
                simd::store(channels[2].data(), color.z);
                simd::store(channels[3].data(), opacity);
                for (size_t l = 0; l < lanes_used; ++l)
                {
                    Fragment &fragment = arena.fragments[first + l];
                    for (size_t c = 0; c < 4; ++c)
                    {
                        fragment.color[c] = channels[c][l];
                    }
                }
                if (!transmission || out.transmissive == 0)
                {
                    continue;
                }
                alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 6> extras{};
                simd::store(extras[0].data(), weight.x);
                simd::store(extras[1].data(), weight.y);
                simd::store(extras[2].data(), weight.z);
                simd::store(extras[3].data(), offset.x);
                simd::store(extras[4].data(), offset.y);
                simd::store(extras[5].data(), blur);
                for (uint32_t through = out.transmissive; through != 0; through &= through - 1)
                {
                    const auto l = static_cast<size_t>(std::countr_zero(through));
                    Fragment &fragment = arena.fragments[first + l];
                    const ShadeMaterial &m = *frame.instances[fragment.instance].material;
                    // The coverage of the material's mode; a masked fragment below its cutoff, or
                    // with NaN opacity, covers nothing and composites as no fragment.
                    float a = fragment.color[3];
                    if (m.coverage == prep::AlphaClass::Mask)
                    {
                        a = a >= m.alpha_cutoff ? 1.0f : 0.0f;
                    }
                    else if (m.coverage == prep::AlphaClass::Opaque)
                    {
                        a = 1.0f;
                    }
                    fragment.color[3] = static_cast<float>(unorm8_of(a)) / 255.0f;
                    FragmentExtras &e = arena.extras[first + l];
                    e.weight[0] = extras[0][l];
                    e.weight[1] = extras[1][l];
                    e.weight[2] = extras[2][l];
                    e.offset[0] = half_of(extras[3][l]);
                    e.offset[1] = half_of(extras[4][l]);
                    e.blur = unorm8_of(extras[5][l]);
                }
            }
        }

        // The variants other than PBR without flat shading, out of line: that one stays inlined in
        // the kernels as it was before the others existed, and tools/check_vectorized.py finds
        // each tile variant by its symbol.
        template <ShadeStyle Style, bool Flat>
        RASTERMINAL_NOINLINE void
        shade_tile_variant(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
        {
            shade_rows<Style, Flat>(frame, tile, radiance);
        }

        template <ShadeStyle Style, bool Flat>
        RASTERMINAL_NOINLINE void
        shade_fragments_variant(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept
        {
            shade_fragment_runs<Style, Flat>(frame, tile, arena);
        }

        // The tile's overlay planes, in a pass of their own so that the style variants compile as
        // they do for frames without an overlay. With an inspection view `View` this pass shades
        // the tile instead of the style: triangle pixels take the view's color in the overlay and
        // no radiance, and the ground its transmittance.
        template <frame::Inspect View, bool Flat>
        RASTERMINAL_NOINLINE void
        overlay_rows(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
        {
            constexpr bool view = View != frame::Inspect::None;
            const uint32_t end_y = tile.y + TILE_SIZE < frame.height ? TILE_SIZE : frame.height - tile.y;
            Lanes lanes{};
            std::array<uint64_t, LANES> lane_keys{};
            lane_keys.fill(~uint64_t{ 0 });
            // Set up by the views that read more than the edge functions; the other instantiations
            // leave them unused.
            // NOLINTBEGIN(misc-const-correctness)
            [[maybe_unused]] Triangle cached{};
            [[maybe_unused]] uint64_t cached_key = ~uint64_t{ 0 };
            // NOLINTEND(misc-const-correctness)
            for (uint32_t row = 0; row < end_y; ++row)
            {
                for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
                {
                    const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                    const simd::u32v ids = simd::loadu(tile.instance + offset);
                    const m32v hit = ids != simd::u32v(NO_GEOMETRY);
                    const uint32_t covered = simd::bitmask(hit);
                    // composite_tile reads no radiance for a run without geometry, but in tiles
                    // with transparent fragments it reads the overlay of every run.
                    if (covered == 0)
                    {
                        clear_overlay(radiance.overlay, offset);
                        continue;
                    }
                    const m32v on_ground = ids == simd::u32v(GROUND_INSTANCE);
                    const uint32_t ground = frame.ground != nullptr ? simd::bitmask(on_ground) : 0u;
                    const uint32_t drawn = covered & ~ground;
                    if (drawn != 0)
                    {
                        const Run run = row_run(frame, tile, offset, tile.x + column, tile.y + row);
                        if constexpr (view)
                        {
                            const real3 color =
                                view_color<View, Flat>(frame, run, drawn, lanes, lane_keys, cached, cached_key);
                            put_overlay(frame, run, drawn, lanes, lane_keys, &color, radiance.overlay, offset);
                        }
                        else
                        {
                            load_edges(frame, run, drawn, lanes, lane_keys, cached.element);
                            put_overlay(frame, run, drawn, lanes, lane_keys, nullptr, radiance.overlay, offset);
                        }
                    }
                    else
                    {
                        clear_overlay(radiance.overlay, offset);
                    }
                    if constexpr (view)
                    {
                        f32v t = simd::select(hit, f32v(0.0f), f32v(1.0f));
                        if (ground != 0)
                        {
                            const f32v ao = tile.ao != nullptr ? ao_of(tile.ao + offset) : f32v(1.0f);
                            t = simd::select(
                                on_ground, ground_transmittance(frame, tile, offset, tile.x + column, tile.y + row, ao),
                                t
                            );
                        }
                        simd::storeu(radiance.r + offset, f32v(0.0f));
                        simd::storeu(radiance.g + offset, f32v(0.0f));
                        simd::storeu(radiance.b + offset, f32v(0.0f));
                        simd::storeu(radiance.tr + offset, t);
                    }
                }
            }
        }

        // Eight Wireframe segments of one draw-instance, set up across lanes as element_of and
        // element_quad set up each one, operation for operation, so every lane holds the bits the
        // scalar setup gives. The quad's edge functions are taken at the tile's top-left pixel.
        struct WireLanes
        {
            // Local ends: x, y and z of the first, then of the second.
            alignas(LANE_ALIGN) float ends[6][LANES];
            alignas(LANE_ALIGN) float x[LANES]; // the clipped first end, render pixels
            alignas(LANE_ALIGN) float y[LANES];
            alignas(LANE_ALIGN) float nx[LANES];
            alignas(LANE_ALIGN) float ny[LANES];
            // Quad's edge k at the tile's pixel (dx, dy): c[k] + a[k] dx + b[k] dy. Within
            // +-2^30, which keeps every sign over the tile and its sums within int32.
            alignas(LANE_ALIGN) int32_t a[4][LANES];
            alignas(LANE_ALIGN) int32_t b[4][LANES];
            alignas(LANE_ALIGN) int32_t c[4][LANES];
            // The pixels of the tile within the quad's bounds, inclusive.
            alignas(LANE_ALIGN) int32_t x0[LANES];
            alignas(LANE_ALIGN) int32_t x1[LANES];
            alignas(LANE_ALIGN) int32_t y0[LANES];
            alignas(LANE_ALIGN) int32_t y1[LANES];
        };

        // Snapped corners within this many 1/256 pixels of the tile's corner keep the edge
        // functions' products below 2^30 each, so they evaluate in int32.
        constexpr int32_t WIRE_NEAR = 16384;

        // Sets up `count` lanes from their ends through clip rows `rows`, with `half` the line's half
        // width, for the tile at render pixel (tile_x, tile_y). Returns a bit per lane whose segment
        // the scalar setup keeps and whose quad's bounds reach a pixel of the tile.
        uint32_t wire_lanes(
            const ShadeFrame &f,
            const float (&rows)[4][4],
            float half,
            uint32_t count,
            int32_t tile_x,
            int32_t tile_y,
            WireLanes &l
        ) noexcept
        {
            const auto width = static_cast<float>(f.width);
            const auto height = static_cast<float>(f.height);
            f32v a[4];
            f32v b[4];
            {
                const f32v ax = simd::load(l.ends[0]);
                const f32v ay = simd::load(l.ends[1]);
                const f32v az = simd::load(l.ends[2]);
                const f32v bx = simd::load(l.ends[3]);
                const f32v by = simd::load(l.ends[4]);
                const f32v bz = simd::load(l.ends[5]);
                for (size_t r = 0; r < 4; ++r)
                {
                    const float *row = rows[r];
                    a[r] = (row[0] * ax) + (row[1] * ay) + (row[2] * az) + row[3];
                    b[r] = (row[0] * bx) + (row[1] * by) + (row[2] * bz) + row[3];
                }
            }
            const float guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / width);
            const float guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / height);
            const auto distances = [guard_x, guard_y](const f32v(&v)[4], f32v(&d)[5]) SIMD_LAMBDA
            {
                d[0] = v[3] - v[2];
                d[1] = (guard_x * v[3]) - v[0];
                d[2] = (guard_x * v[3]) + v[0];
                d[3] = (guard_y * v[3]) - v[1];
                d[4] = (guard_y * v[3]) + v[1];
            };
            f32v da[5];
            f32v db[5];
            distances(a, da);
            distances(b, db);
            // std::max and std::min's choices, which keep the first argument on a tie or a NaN.
            f32v first(0.0f);
            f32v last(1.0f);
            m32v kept = simd::lane_indices() < i32v(count);
            for (size_t k = 0; k < 5; ++k)
            {
                const m32v in_a = da[k] >= 0.0f;
                const m32v in_b = db[k] >= 0.0f;
                kept = kept & (in_a | in_b);
                const f32v cut = da[k] / (da[k] - db[k]);
                first = simd::select(~in_a & (first < cut), cut, first);
                last = simd::select(in_a & ~in_b & (cut < last), cut, last);
            }
            kept = kept & (first <= last);
            f32v x[2];
            f32v y[2];
            for (size_t end = 0; end < 2; ++end)
            {
                const f32v t = end == 0 ? first : last;
                f32v v[4];
                for (size_t r = 0; r < 4; ++r)
                {
                    v[r] = a[r] + ((b[r] - a[r]) * t);
                }
                const f32v inverse_w = 1.0f / v[3];
                x[end] = ((v[0] * inverse_w * 0.5f) + 0.5f) * width;
                y[end] = (0.5f - (v[1] * inverse_w * 0.5f)) * height;
            }
            const f32v dx = x[1] - x[0];
            const f32v dy = y[1] - y[0];
            const f32v squared = (dx * dx) + (dy * dy);
            kept = kept & (squared > 0.0f) & (squared < std::numeric_limits<float>::infinity());
            const f32v inverse_length = simd::sqrt(1.0f / squared);
            const f32v nx = -dy * inverse_length;
            const f32v ny = dx * inverse_length;
            simd::store(l.x, x[0]);
            simd::store(l.y, y[0]);
            simd::store(l.nx, nx);
            simd::store(l.ny, ny);

            const float reach = half + 0.5f;
            const f32v ox = nx * reach;
            const f32v oy = ny * reach;
            const i32v sx[4] = { reconstruct::snap(x[0] + ox), reconstruct::snap(x[0] - ox),
                                 reconstruct::snap(x[1] - ox), reconstruct::snap(x[1] + ox) };
            const i32v sy[4] = { reconstruct::snap(y[0] + oy), reconstruct::snap(y[0] - oy),
                                 reconstruct::snap(y[1] - oy), reconstruct::snap(y[1] + oy) };
            const i32v origin_x(tile_x * SUBPIXEL_ONE);
            const i32v origin_y(tile_y * SUBPIXEL_ONE);
            m32v near = kept;
            i32v rx[4];
            i32v ry[4];
            for (size_t k = 0; k < 4; ++k)
            {
                rx[k] = sx[k] - origin_x;
                ry[k] = sy[k] - origin_y;
                near = near & (simd::abs(rx[k]) < WIRE_NEAR) & (simd::abs(ry[k]) < WIRE_NEAR);
            }
            for (size_t k = 0; k < 4; ++k)
            {
                const size_t to = (k + 1) % 4;
                const i32v ex = sx[to] - sx[k];
                const i32v ey = sy[to] - sy[k];
                // quad_of's top-left rule.
                const i32v exclusive = simd::select((ey > 0) | ((ey == 0) & (ex <= 0)), i32v(1), i32v(0));
                simd::store(l.a[k], -ey);
                simd::store(l.b[k], ex);
                // Wrapping arithmetic: exact for near lanes, and far lanes are redone below.
                const simd::u32v sum = (simd::as_u32(ey) * simd::as_u32(rx[k])) -
                                       (simd::as_u32(ex) * simd::as_u32(ry[k])) +
                                       (simd::as_u32(ex - ey) * simd::u32v(SUBPIXEL_HALF)) - simd::as_u32(exclusive);
                simd::store(l.c[k], simd::as_i32(sum) >> 8);
            }
            const i32v left = simd::min(simd::min(sx[0], sx[1]), simd::min(sx[2], sx[3]));
            const i32v right = simd::max(simd::max(sx[0], sx[1]), simd::max(sx[2], sx[3]));
            const i32v top = simd::min(simd::min(sy[0], sy[1]), simd::min(sy[2], sy[3]));
            const i32v bottom = simd::max(simd::max(sy[0], sy[1]), simd::max(sy[2], sy[3]));
            constexpr auto last_pixel = static_cast<int32_t>(TILE_SIZE - 1);
            const auto frame_x = static_cast<int32_t>(f.width) - 1 - tile_x;
            const auto frame_y = static_cast<int32_t>(f.height) - 1 - tile_y;
            const i32v x0 = simd::max(((left - SUBPIXEL_HALF + SUBPIXEL_ONE - 1) >> 8) - tile_x, i32v(0));
            const i32v x1 = simd::min(((right - SUBPIXEL_HALF) >> 8) - tile_x, i32v(std::min(frame_x, last_pixel)));
            const i32v y0 = simd::max(((top - SUBPIXEL_HALF + SUBPIXEL_ONE - 1) >> 8) - tile_y, i32v(0));
            const i32v y1 = simd::min(((bottom - SUBPIXEL_HALF) >> 8) - tile_y, i32v(std::min(frame_y, last_pixel)));
            simd::store(l.x0, x0);
            simd::store(l.x1, x1);
            simd::store(l.y0, y0);
            simd::store(l.y1, y1);
            const uint32_t drawn = simd::bitmask(kept & (x0 <= x1) & (y0 <= y1));
            // Far corners take each edge's constant in int64, as quad_of does, then the clamp.
            const uint32_t far_lanes = drawn & ~simd::bitmask(near);
            if (far_lanes == 0)
            {
                return drawn;
            }
            alignas(LANE_ALIGN) int32_t corner_x[4][LANES];
            alignas(LANE_ALIGN) int32_t corner_y[4][LANES];
            for (size_t k = 0; k < 4; ++k)
            {
                simd::store(corner_x[k], rx[k]);
                simd::store(corner_y[k], ry[k]);
            }
            for (uint32_t far = far_lanes; far != 0; far &= far - 1)
            {
                const auto lane = static_cast<size_t>(std::countr_zero(far));
                for (size_t k = 0; k < 4; ++k)
                {
                    const size_t to = (k + 1) % 4;
                    const int64_t ex = int64_t{ corner_x[to][lane] } - corner_x[k][lane];
                    const int64_t ey = int64_t{ corner_y[to][lane] } - corner_y[k][lane];
                    const auto exclusive = static_cast<int64_t>(
                        static_cast<unsigned>(ey > 0) |
                        (static_cast<unsigned>(ey == 0) & static_cast<unsigned>(ex <= 0))
                    );
                    const int64_t at_origin = (ey * corner_x[k][lane]) - (ex * corner_y[k][lane]);
                    constexpr int64_t bound = 1'073'741'824;
                    l.c[k][lane] = static_cast<int32_t>(std::clamp(
                        reconstruct::floor_div_subpixel(at_origin + ((ex - ey) * SUBPIXEL_HALF) - exclusive), -bound,
                        bound
                    ));
                }
            }
            return drawn;
        }

        // Composites the coverage of lane `lane` of `l` into the tile's coverage plane, LANES
        // columns of a row at a time.
        void wire_lane(
            const WireLanes &l, size_t lane, const f32v &half, int32_t tile_x, int32_t tile_y, float *coverage
        ) noexcept
        {
            const i32v lanes = simd::lane_indices();
            const int32_t x0 = l.x0[lane];
            const int32_t x1 = l.x1[lane];
            const int32_t y0 = l.y0[lane];
            const int32_t y1 = l.y1[lane];
            const float ex = l.x[lane];
            const float ey = l.y[lane];
            const float nx = l.nx[lane];
            const float ny = l.ny[lane];
            // A quad narrower than LANES columns takes one group, which stays within the row; a
            // wider one takes aligned groups.
            constexpr auto last_group = static_cast<int32_t>(TILE_SIZE - LANES);
            const bool narrow = x1 - x0 < LANES;
            const int32_t start = narrow ? std::min(x0, last_group) : (x0 / LANES) * LANES;
            int32_t step_x[4];
            int32_t step_y[4];
            i32v row[4];
            for (size_t k = 0; k < 4; ++k)
            {
                step_x[k] = l.a[k][lane];
                step_y[k] = l.b[k][lane];
                row[k] = i32v(l.c[k][lane] + (step_x[k] * start) + (step_y[k] * y0)) + (lanes * step_x[k]);
            }
            // The distance to the line is |across + down| with the two products of the scalar
            // setup's dot product.
            const auto put = [&](const m32v &covered, const f32v &across, int32_t r, int32_t left) SIMD_LAMBDA
            {
                const f32v down((static_cast<float>(tile_y + r) + 0.5f - ey) * ny);
                const f32v distance = simd::abs(across + down);
                const f32v a = simd::select(covered, wide::line_coverage(distance, half), f32v(0.0f));
                float *pixels = coverage + (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                simd::storeu(pixels, a + (simd::loadu(pixels) * (1.0f - a)));
            };
            if (narrow)
            {
                const i32v column = lanes + start;
                const m32v inside = (column >= x0) & (column <= x1);
                const f32v across = (simd::to_f32(column + tile_x) + 0.5f - ex) * nx;
                for (int32_t r = y0; r <= y1; ++r)
                {
                    const m32v covered = ((row[0] | row[1] | row[2] | row[3]) >= 0) & inside;
                    if (simd::any(covered))
                    {
                        put(covered, across, r, start);
                    }
                    for (size_t k = 0; k < 4; ++k)
                    {
                        row[k] = row[k] + step_y[k];
                    }
                }
                return;
            }
            for (int32_t r = y0; r <= y1; ++r)
            {
                for (int32_t left = start; left <= x1; left += LANES)
                {
                    const i32v column = lanes + left;
                    const int32_t offset = left - start;
                    i32v sign_bits(0);
                    for (size_t k = 0; k < 4; ++k)
                    {
                        sign_bits = sign_bits | (row[k] + i32v(offset * step_x[k]));
                    }
                    const m32v covered = (sign_bits >= 0) & (column >= x0) & (column <= x1);
                    if (simd::any(covered))
                    {
                        put(covered, (simd::to_f32(column + tile_x) + 0.5f - ex) * nx, r, left);
                    }
                }
                for (size_t k = 0; k < 4; ++k)
                {
                    row[k] = row[k] + step_y[k];
                }
            }
        }

        // The Wireframe style's overlay: from (0, 0), each segment the tile's wire bins hold
        // composites (wire_color * c, c) with `over` in bin order, c being line_coverage at a
        // covered pixel center's distance to the segment's line. With one color for every segment,
        // `over` keeps the color at wire_color times the coverage, so the segments composite
        // coverage alone and the color planes follow from it, which changes only rounding. Runs of
        // up to LANES entries of one draw-instance are set up together.
        RASTERMINAL_NOINLINE void
        wire_rows(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
        {
            float *overlay = radiance.overlay;
            float *coverage = overlay + (size_t{ 3 } * TILE_PIXELS);
            for (size_t i = 0; i < TILE_PIXELS; i += LANES)
            {
                simd::storeu(coverage + i, f32v(0.0f));
            }
            const auto tile_x = static_cast<int32_t>(tile.x);
            const auto tile_y = static_cast<int32_t>(tile.y);
            WireLanes lanes{};
            size_t cursor = 0;
            for (size_t c = 0; c < tile.wire_chunk_count; ++c)
            {
                const BinChunk &chunk = tile.wire_chunks[c];
                const uint32_t end = chunk.tile_start[tile.tile + 1];
                for (uint32_t entry = chunk.tile_start[tile.tile]; entry < end;)
                {
                    size_t element = chunk.first + (chunk.entries[entry] & ENTRY_INDEX);
                    const ElementDraw &draw =
                        reconstruct::element_draw(tile.wire_draws, tile.wire_draw_count, element, cursor);
                    const size_t draw_end = draw.first + (size_t{ draw.count } * draw.instance_count);
                    uint32_t index = 0;
                    const uint32_t instance = reconstruct::element_instance(draw, element - draw.first, index);
                    uint32_t count = 0;
                    for (;;)
                    {
                        uint32_t v[2];
                        reconstruct::element_vertices(ElementKind::Wire, draw.indices, index, v);
                        const vec3 &p0 = draw.positions[v[0]];
                        const vec3 &p1 = draw.positions[v[1]];
                        lanes.ends[0][count] = p0.x;
                        lanes.ends[1][count] = p0.y;
                        lanes.ends[2][count] = p0.z;
                        lanes.ends[3][count] = p1.x;
                        lanes.ends[4][count] = p1.y;
                        lanes.ends[5][count] = p1.z;
                        ++count;
                        ++entry;
                        if (count == LANES || entry == end)
                        {
                            break;
                        }
                        element = chunk.first + (chunk.entries[entry] & ENTRY_INDEX);
                        if (element >= draw_end ||
                            reconstruct::element_instance(draw, element - draw.first, index) != instance)
                        {
                            break;
                        }
                    }
                    const uint32_t drawn =
                        wire_lanes(frame, frame.instances[instance].clip_rows, draw.half, count, tile_x, tile_y, lanes);
                    const f32v half(draw.half);
                    for (uint32_t bits = drawn; bits != 0; bits &= bits - 1)
                    {
                        wire_lane(lanes, static_cast<size_t>(std::countr_zero(bits)), half, tile_x, tile_y, coverage);
                    }
                }
            }
            const real3 color = broadcast(frame.wire_color);
            for (size_t i = 0; i < TILE_PIXELS; i += LANES)
            {
                const f32v a = simd::loadu(coverage + i);
                simd::storeu(overlay + i, color.x * a);
                simd::storeu(overlay + TILE_PIXELS + i, color.y * a);
                simd::storeu(overlay + (size_t{ 2 } * TILE_PIXELS) + i, color.z * a);
            }
        }
    } // namespace

    // An inspection view, or else the style and flat shading, pick the variant per tile, and edges
    // and the back-face highlight add the overlay pass, or the Wireframe style its lines. Unlit and
    // the base color and UV checker views have no flat variant, as they read no shading normal.
    void shade_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
    {
        switch (frame.inspect)
        {
        case frame::Inspect::None:
            break;
        case frame::Inspect::BaseColor:
            overlay_rows<frame::Inspect::BaseColor, false>(frame, tile, radiance);
            return;
        case frame::Inspect::Normals:
            if (frame.flat_shading)
            {
                overlay_rows<frame::Inspect::Normals, true>(frame, tile, radiance);
            }
            else
            {
                overlay_rows<frame::Inspect::Normals, false>(frame, tile, radiance);
            }
            return;
        case frame::Inspect::UvChecker:
            overlay_rows<frame::Inspect::UvChecker, false>(frame, tile, radiance);
            return;
        }
        const bool flat = frame.flat_shading;
        switch (frame.style)
        {
        case ShadeStyle::Pbr:
            if (flat)
            {
                shade_tile_variant<ShadeStyle::Pbr, true>(frame, tile, radiance);
            }
            else
            {
                shade_rows<ShadeStyle::Pbr, false>(frame, tile, radiance);
            }
            break;
        case ShadeStyle::SolidStudio:
            if (flat)
            {
                shade_tile_variant<ShadeStyle::SolidStudio, true>(frame, tile, radiance);
            }
            else
            {
                shade_tile_variant<ShadeStyle::SolidStudio, false>(frame, tile, radiance);
            }
            break;
        case ShadeStyle::SolidMatcap:
            if (flat)
            {
                shade_tile_variant<ShadeStyle::SolidMatcap, true>(frame, tile, radiance);
            }
            else
            {
                shade_tile_variant<ShadeStyle::SolidMatcap, false>(frame, tile, radiance);
            }
            break;
        case ShadeStyle::Unlit:
            shade_tile_variant<ShadeStyle::Unlit, false>(frame, tile, radiance);
            break;
        }
        if (frame.wire)
        {
            // Null in a tile no Wireframe segment reaches (cpu_backend.cpp).
            if (radiance.overlay != nullptr)
            {
                wire_rows(frame, tile, radiance);
            }
        }
        else if (frame.overlay)
        {
            overlay_rows<frame::Inspect::None, false>(frame, tile, radiance);
        }
    }

    void shade_fragments(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept
    {
        const bool flat = frame.flat_shading;
        switch (frame.style)
        {
        case ShadeStyle::Pbr:
            if (flat)
            {
                shade_fragments_variant<ShadeStyle::Pbr, true>(frame, tile, arena);
            }
            else
            {
                shade_fragment_runs<ShadeStyle::Pbr, false>(frame, tile, arena);
            }
            return;
        case ShadeStyle::SolidStudio:
            if (flat)
            {
                shade_fragments_variant<ShadeStyle::SolidStudio, true>(frame, tile, arena);
            }
            else
            {
                shade_fragments_variant<ShadeStyle::SolidStudio, false>(frame, tile, arena);
            }
            return;
        case ShadeStyle::SolidMatcap:
            if (flat)
            {
                shade_fragments_variant<ShadeStyle::SolidMatcap, true>(frame, tile, arena);
            }
            else
            {
                shade_fragments_variant<ShadeStyle::SolidMatcap, false>(frame, tile, arena);
            }
            return;
        case ShadeStyle::Unlit:
            shade_fragments_variant<ShadeStyle::Unlit, false>(frame, tile, arena);
            return;
        }
    }

    namespace
    {
        // The composite order: nearer first (reverse-Z depth, larger is nearer), then the lower
        // draw-instance index, then the lower primitive index. No two fragments of a pixel have the
        // same instance and primitive, so the order is total.
        bool composites_before(const Fragment &a, const Fragment &b) noexcept
        {
            if (a.depth != b.depth)
            {
                return a.depth > b.depth;
            }
            if (a.instance != b.instance)
            {
                return a.instance < b.instance;
            }
            return (a.primitive & PRIMITIVE_INDEX) < (b.primitive & PRIMITIVE_INDEX);
        }

        // Pixels with more fragments than this sort with std::sort; fewer with insertion, which
        // most pixels need.
        constexpr uint32_t INSERTION_SORT = 16;

        // The magnitude bits of the half float 1/16.
        constexpr uint32_t SIXTEENTH_HALF = 0x2C00U;

        // Whether a transmission fragment refracts, as transparent_lists.slang's refracts: it
        // covers something and shifts the backdrop by a sixteenth of a render pixel or more, or
        // blurs it at least as much as code r_min does. The stored codes and halves compare as
        // integers, so both runs over the tiles and both backends find the same fragments.
        bool refracts(const Fragment &f, const FragmentExtras &e, uint32_t r_min) noexcept
        {
            const uint32_t shift = std::max<uint32_t>(e.offset[0] & 0x7FFFU, e.offset[1] & 0x7FFFU);
            return f.color[3] > 0.0f && (shift >= SIXTEENTH_HALF || e.blur >= r_min);
        }

        // A finite half float's value.
        float float_of_half(uint16_t half) noexcept
        {
            // The magnitude's bits in a float's place give it times 2^-112, subnormals included.
            const float magnitude = std::bit_cast<float>(uint32_t{ half & 0x7FFFU } << 13U) * 0x1p112f;
            return std::bit_cast<float>(std::bit_cast<uint32_t>(magnitude) | (uint32_t{ half & 0x8000U } << 16U));
        }

        // What a pixel's refracting fragment `j` and the backdrop behind it leave under the
        // fragments in front, which add lf and let tf through, as post.slang's refracted: j's own
        // light, the backdrop at the pixel (x, y) through what j does not cover and, through what it
        // covers, the backdrop at j's offset blurred by its roughness. The offset sample gives way
        // to the pixel's own where the backdrop's content there lies in front of j. Returns the
        // mean of tf times what j lets through, which dims the overlay.
        float refracted(
            const Backdrop &b,
            const Fragment &j,
            const FragmentExtras &e,
            uint32_t x,
            uint32_t y,
            const std::array<float, 3> &lf,
            const std::array<float, 3> &tf,
            std::array<float, 3> &l,
            std::array<float, 3> &t
        ) noexcept
        {
            const BackdropLevel &base = b.levels[0];
            const float roughness = static_cast<float>(e.blur) * (1.0f / 255.0f);
            const float lod = scalar::backdrop_lod(roughness, b.width_scale, static_cast<float>(b.chain_top));
            const float qx = static_cast<float>(x) + float_of_half(e.offset[0]);
            const float qy = static_cast<float>(y) + float_of_half(e.offset[1]);
            const BackdropTexel here = backdrop_texel(b.texels, base, x, y);
            const BackdropTexel there = backdrop_sample(b.texels, b.levels.data(), b.built_top, qx, qy, lod);
            const auto nearest = [](float q, uint32_t size)
            { return static_cast<uint32_t>(std::clamp(std::floor(q + 0.5f), 0.0f, static_cast<float>(size - 1))); };
            const float depth_b =
                b.depth[(size_t{ nearest(qy, base.height) } * b.depth_stride) + nearest(qx, base.width)];
            const scalar::real4 terms(b.guard.terms[0], b.guard.terms[1], b.guard.terms[2], b.guard.terms[3]);
            const float g = scalar::depth_guard(j.depth, depth_b, terms, b.guard.eps_scale, b.guard.eps_offset);
            const scalar::real3 shifted_l = scalar::lerp(here.radiance, there.radiance, g);
            const scalar::real3 shifted_t = scalar::lerp(here.transmittance, there.transmittance, g);
            const std::array<float, 3> here_l = { here.radiance.x, here.radiance.y, here.radiance.z };
            const std::array<float, 3> here_t = { here.transmittance.x, here.transmittance.y, here.transmittance.z };
            const std::array<float, 3> through_l = { shifted_l.x, shifted_l.y, shifted_l.z };
            const std::array<float, 3> through_t = { shifted_t.x, shifted_t.y, shifted_t.z };
            const float a = j.color[3];
            float dim = 0.0f;
            for (size_t c = 0; c < 3; ++c)
            {
                const float w = e.weight[c];
                l[c] = lf[c] + (tf[c] * ((a * j.color[c]) + ((1.0f - a) * here_l[c]) + (a * w * through_l[c])));
                t[c] = tf[c] * (((1.0f - a) * here_t[c]) + (a * w * through_t[c]));
                dim += tf[c] * ((1.0f - a) + (a * w));
            }
            return dim * (1.0f / 3.0f);
        }
    } // namespace

    // The front-to-back recurrences over the opaque result: from Lf = 0 and Tf = 1, a blend
    // fragment adds Tf a c to Lf and scales Tf by 1 - a, an additive one adds Tf a c, a multiply
    // one scales Tf by lerp(1, c, a), and a transmission one with radiance S and background weight
    // W adds Tf a S and scales Tf by (1 - a) + a W; then L = Lf + Tf L and T = Tf T. There is no
    // early exit on opacity, so every fragment counts whatever the depth of the pixel's list.
    bool resolve_fragments(
        const ShadeFrame &frame,
        const TileJob &tile,
        const FragmentArena &arena,
        const TileRadiance &radiance,
        Resolve mode
    ) noexcept
    {
        const uint32_t end_y =
            std::min(arena.row_end, tile.y + TILE_SIZE < frame.height ? TILE_SIZE : frame.height - tile.y);
        // Pixels without geometry hold no radiance from shade_tile (it skips their runs); they
        // start at L = 0, T = 1 here, and every pixel of the arena's rows gets the per-channel
        // planes. The backdrop's depth starts at the opaque depth.
        for (uint32_t row = arena.row_begin; row < end_y; ++row)
        {
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                const m32v hit = simd::loadu(tile.instance + offset) != simd::u32v(NO_GEOMETRY);
                const f32v t = simd::select(hit, simd::loadu(radiance.tr + offset), f32v(1.0f));
                simd::storeu(radiance.r + offset, simd::select(hit, simd::loadu(radiance.r + offset), f32v(0.0f)));
                simd::storeu(radiance.g + offset, simd::select(hit, simd::loadu(radiance.g + offset), f32v(0.0f)));
                simd::storeu(radiance.b + offset, simd::select(hit, simd::loadu(radiance.b + offset), f32v(0.0f)));
                simd::storeu(radiance.tr + offset, t);
                simd::storeu(radiance.tg + offset, t);
                simd::storeu(radiance.tb + offset, t);
                if (mode == Resolve::Backdrop)
                {
                    simd::storeu(radiance.backdrop_depth + offset, simd::loadu(tile.depth + offset));
                    simd::storeu(radiance.refracting_depth + offset, f32v(0.0f));
                }
            }
        }

        // The fragments grouped by pixel in arena.order: pixel p's from start[p] to start[p + 1].
        std::array<uint32_t, TILE_PIXELS + 1> start{};
        const auto count = static_cast<uint32_t>(arena.count);
        for (uint32_t i = 0; i < count; ++i)
        {
            ++start[arena.fragments[i].pixel + 1];
        }
        for (size_t p = 0; p < TILE_PIXELS; ++p)
        {
            start[p + 1] += start[p];
        }
        std::array<uint32_t, TILE_PIXELS> cursor{};
        std::copy(start.begin(), start.end() - 1, cursor.begin());
        for (uint32_t i = 0; i < count; ++i)
        {
            arena.order[cursor[arena.fragments[i].pixel]++] = i;
        }

        const Fragment *fragments = arena.fragments;
        const auto before = [fragments](uint32_t a, uint32_t b)
        { return composites_before(fragments[a], fragments[b]); };
        const bool walk = mode != Resolve::Layers;
        const uint32_t r_min = walk ? frame.backdrop->r_min : 0;
        bool any_refracting = false;
        for (size_t p = 0; p < TILE_PIXELS; ++p)
        {
            uint32_t *list = arena.order + start[p];
            const uint32_t n = start[p + 1] - start[p];
            if (n == 0)
            {
                continue;
            }
            if (n <= INSERTION_SORT)
            {
                for (uint32_t i = 1; i < n; ++i)
                {
                    const uint32_t moving = list[i];
                    uint32_t j = i;
                    for (; j > 0 && before(moving, list[j - 1]); --j)
                    {
                        list[j] = list[j - 1];
                    }
                    list[j] = moving;
                }
            }
            else
            {
                std::sort(list, list + n, before);
            }
            std::array<float, 3> lf{};
            std::array<float, 3> tf = { 1.0f, 1.0f, 1.0f };
            // The first refracting fragment, and the first one lf and tf hold.
            const Fragment *refracting = nullptr;
            const FragmentExtras *refracting_extras = nullptr;
            const Fragment *first = nullptr;
            for (uint32_t i = 0; i < n; ++i)
            {
                const Fragment &f = fragments[list[i]];
                const float a = f.color[3];
                const auto blend_mode = static_cast<prep::BlendMode>(f.primitive >> BLEND_MODE_SHIFT);
                // Masked glass below its cutoff is no fragment, as the GPU appends no node for it:
                // its depth is not the backdrop's.
                if (blend_mode == prep::BlendMode::Transmission && a == 0.0f &&
                    frame.instances[f.instance].material->coverage == prep::AlphaClass::Mask)
                {
                    continue;
                }
                if (walk && blend_mode == prep::BlendMode::Transmission && refracting == nullptr &&
                    refracts(f, arena.extras[list[i]], r_min))
                {
                    refracting = &f;
                    refracting_extras = &arena.extras[list[i]];
                    if (mode == Resolve::Refract)
                    {
                        break;
                    }
                    // What lies behind starts over.
                    lf = {};
                    tf = { 1.0f, 1.0f, 1.0f };
                    first = nullptr;
                    continue;
                }
                if (first == nullptr)
                {
                    first = &f;
                }
                switch (blend_mode)
                {
                case prep::BlendMode::Blend:
                    for (size_t c = 0; c < 3; ++c)
                    {
                        lf[c] += tf[c] * a * f.color[c];
                        tf[c] *= 1.0f - a;
                    }
                    break;
                case prep::BlendMode::Additive:
                    for (size_t c = 0; c < 3; ++c)
                    {
                        lf[c] += tf[c] * a * f.color[c];
                    }
                    break;
                case prep::BlendMode::Multiply:
                    // m = lerp(1, base color, a).
                    for (size_t c = 0; c < 3; ++c)
                    {
                        tf[c] *= 1.0f + (a * (f.color[c] - 1.0f));
                    }
                    break;
                case prep::BlendMode::Transmission:
                {
                    const FragmentExtras &e = arena.extras[list[i]];
                    for (size_t c = 0; c < 3; ++c)
                    {
                        lf[c] += tf[c] * a * f.color[c];
                        tf[c] *= (1.0f - a) + (a * e.weight[c]);
                    }
                    break;
                }
                }
            }
            any_refracting = any_refracting || refracting != nullptr;
            float *const l[3] = { radiance.r + p, radiance.g + p, radiance.b + p };
            float *const t[3] = { radiance.tr + p, radiance.tg + p, radiance.tb + p };
            if (mode == Resolve::Refract && refracting != nullptr)
            {
                std::array<float, 3> lr{};
                std::array<float, 3> tr{};
                const float dim = refracted(
                    *frame.backdrop, *refracting, *refracting_extras, tile.x + static_cast<uint32_t>(p % TILE_SIZE),
                    tile.y + static_cast<uint32_t>(p / TILE_SIZE), lf, tf, lr, tr
                );
                if (radiance.overlay != nullptr)
                {
                    for (size_t plane = 0; plane < 4; ++plane)
                    {
                        radiance.overlay[(plane * TILE_PIXELS) + p] *= dim;
                    }
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    // Additive layers can sum past the half range the stored radiance keeps to.
                    *l[c] = std::min(lr[c], MAX_HALF);
                    *t[c] = tr[c];
                }
                continue;
            }
            if (mode == Resolve::Backdrop)
            {
                if (first != nullptr)
                {
                    radiance.backdrop_depth[p] = first->depth;
                }
                if (refracting != nullptr)
                {
                    radiance.refracting_depth[p] = refracting->depth;
                }
            }
            // Glass in front dims the overlay opaque shading wrote. A tile with a refracting
            // fragment in the backdrop resolve composites again in the second run.
            if (radiance.overlay != nullptr && refracting == nullptr)
            {
                const float mean_tf = (tf[0] + tf[1] + tf[2]) * (1.0f / 3.0f);
                for (size_t plane = 0; plane < 4; ++plane)
                {
                    radiance.overlay[(plane * TILE_PIXELS) + p] *= mean_tf;
                }
            }
            for (size_t c = 0; c < 3; ++c)
            {
                // Additive layers can sum past the half range the stored radiance keeps to.
                *l[c] = std::min(lf[c] + (tf[c] * *l[c]), MAX_HALF);
                *t[c] = tf[c] * *t[c];
            }
        }
        return any_refracting;
    }

    namespace
    {
        // One run's composited samples: display color D, or with a transparent background the
        // premultiplied color P and the coverage alpha.
        struct Composited
        {
            real3 color;
            f32v alpha;
        };

        // Tone mapping, the background blend and the overlay at `overlay` (the run's
        // part of TileRadiance::overlay, null for none) of one run of LANES samples. A run that is
        // not tinted has gray transmittance, all of it in t.x. Inlined by force: GCC keeps it out
        // of line, and passing each run's vectors through memory cost the composite 8%. Inlining
        // encode as well slowed shade_tile by 3%. The overlay is a test per run, not an
        // instantiation: two more composite instantiations pushed GCC past its inline-unit-growth
        // limit, which left parts of PBR shading out of line.
        RASTERMINAL_ALWAYS_INLINE Composited composite_values(
            const ShadeFrame &f,
            const real3 &exposed,
            const real3 &t,
            bool tinted,
            const real3 &back,
            const float *overlay
        ) noexcept
        {
            const Background &bg = f.background;
            const real3 mapped = tone_map(bg.tone_mapper, exposed);
            Composited out;
            if (bg.mode == BackgroundMode::Transparent)
            {
                // alpha = max(1 - mean(T), max(P)).
                const f32v mean_t = tinted ? (t.x + t.y + t.z) * (1.0f / 3.0f) : t.x;
                out = { mapped, simd::max(1.0f - mean_t, simd::max(mapped.x, simd::max(mapped.y, mapped.z))) };
            }
            else
            {
                out = { wide::display_color(mapped, t, back), f32v(1.0f) };
            }
            if (overlay != nullptr)
            {
                // Premultiplied over: D' = D (1 - a) + c, and alpha' = alpha (1 - a) + a.
                const real3 c(
                    simd::loadu(overlay), simd::loadu(overlay + TILE_PIXELS),
                    simd::loadu(overlay + (size_t{ 2 } * TILE_PIXELS))
                );
                const f32v a = simd::loadu(overlay + (size_t{ 3 } * TILE_PIXELS));
                out.color = (out.color * (1.0f - a)) + c;
                if (bg.mode == BackgroundMode::Transparent)
                {
                    out.alpha = (out.alpha * (1.0f - a)) + a;
                }
            }
            return out;
        }

        // The RGBA8 pixels of composited samples at the output size, stored straight.
        i32v encode_composited(const ShadeFrame &f, uint32_t x0, uint32_t y, const Composited &c) noexcept
        {
            if (f.background.mode == BackgroundMode::Transparent)
            {
                const m32v visible = c.alpha >= (1.0f / 255.0f);
                const f32v divisor = simd::select(visible, c.alpha, f32v(1.0f));
                const i32v alpha_codes = simd::trunc_to_i32(
                    simd::select(visible, wide::floor((wide::saturate(c.alpha) * 255.0f) + 0.5f), f32v(0.0f))
                );
                return encode(f.output, x0, y, wide::select(visible, c.color / divisor, real3(0.0f)), alpha_codes);
            }
            return encode(f.output, x0, y, c.color, i32v(255));
        }

        // One run that holds geometry or shows the environment. `covered` holds the lanes of
        // scene geometry, and `hit` those and the ground catcher's, whose radiance is in
        // `radiance`; a tinted run has every lane's radiance and its T per channel. A run
        // that is not empty composites the tile's overlay, if it has one, and so does every run of
        // a Wireframe frame, whose lines cross empty pixels.
        Composited composite_run(
            const ShadeFrame &f,
            const TileRadiance &radiance,
            size_t offset,
            uint32_t x0,
            uint32_t y,
            const m32v &covered,
            const m32v &hit,
            bool empty,
            bool sampled,
            bool tinted,
            const real3 &empty_radiance,
            const real3 &back
        ) noexcept
        {
            const Background &bg = f.background;
            real3 exposed = empty_radiance;
            real3 t(1.0f);
            if (!empty)
            {
                exposed = real3(
                              simd::loadu(radiance.r + offset), simd::loadu(radiance.g + offset),
                              simd::loadu(radiance.b + offset)
                          ) *
                          f.exposure;
                t = tinted ? real3(
                                 simd::loadu(radiance.tr + offset), simd::loadu(radiance.tg + offset),
                                 simd::loadu(radiance.tb + offset)
                             )
                           : real3(simd::loadu(radiance.tr + offset));
            }
            if (sampled && !simd::all(covered))
            {
                // The environment shows through empty pixels as radiance, with T = 0.
                const f32v column = simd::to_f32(simd::lane_indices() + static_cast<int32_t>(x0)) + 0.5f;
                const f32v row_center(static_cast<float>(y) + 0.5f);
                const real3 d(
                    (column * bg.ray_x.x) + (row_center * bg.ray_y.x) + bg.ray_origin.x,
                    (column * bg.ray_x.y) + (row_center * bg.ray_y.y) + bg.ray_origin.y,
                    (column * bg.ray_x.z) + (row_center * bg.ray_y.z) + bg.ray_origin.z
                );
                real3 sky;
                if (bg.source == EnvironmentSource::Equirect)
                {
                    f32v u;
                    f32v v;
                    environment::equirect_uv(d, u, v);
                    sky = environment::sample_equirect(*f.environment, u, v);
                }
                else
                {
                    sky = environment::sample_cube(*f.environment, d, f32v(0.0f));
                }
                // The ground catcher's L = 0 and T = 1 - s let the environment through as L = sky
                // (1 - s) and T = 0, and so does glass with its L and T.
                const real3 behind = sky * bg.scale;
                const real3 through = exposed + (behind * t);
                exposed = wide::select(covered, exposed, tinted ? through : wide::select(hit, through, behind));
                t = wide::select(covered, t, real3(0.0f));
            }
            const float *overlay =
                (!empty || f.wire) && radiance.overlay != nullptr ? radiance.overlay + offset : nullptr;
            return composite_values(f, exposed, t, tinted, back, overlay);
        }
    } // namespace

    namespace
    {
        // The composite over the background. In a gray tile a run without geometry holds no
        // radiance (shade_tile skips it): it is black with full transmittance. Outside the
        // environment background every such run of a row gives the same samples, computed once per
        // row by the same composite_values, and without dithering the same pixels. A tinted tile
        // has radiance and per-channel T in every run. Direct encodes the pixels, or FXAA's words,
        // to the output; otherwise the samples go back to the radiance planes. Both instantiations
        // stay out of line, so the direct loop carries none of the sample path and
        // tools/check_vectorized.py finds each. As one loop, or with both inlined into
        // composite_tile, the direct composite ran 6 to 15% slower.
        template <bool Direct>
        RASTERMINAL_NOINLINE void
        composite(const ShadeFrame &f, const TileJob &tile, const TileRadiance &radiance) noexcept
        {
            const Background &bg = f.background;
            const bool sampled = bg.mode == BackgroundMode::Environment && bg.source != EnvironmentSource::None &&
                                 f.environment != nullptr;
            const real3 empty_radiance = real3(0.0f) * f.exposure;
            const bool tinted = radiance.tg != nullptr;
            // Empty runs carry the Wireframe overlay too, in a tile a segment reaches.
            const bool wired = f.wire && radiance.overlay != nullptr;
            [[maybe_unused]] const bool transparent = bg.mode == BackgroundMode::Transparent;
            real3 solid(0.0f);
            if (bg.mode == BackgroundMode::Color)
            {
                solid = wide::background_color(real3(bg.top.x, bg.top.y, bg.top.z));
            }
            const uint32_t end_x = tile.x + TILE_SIZE < f.width ? tile.x + TILE_SIZE : f.width;
            const uint32_t end_y = tile.y + TILE_SIZE < f.height ? tile.y + TILE_SIZE : f.height;
            [[maybe_unused]] alignas(LANE_ALIGN) int32_t pixels[LANES];
            // The gradient of the tile's rows, LANES at a time: a lane gives the scalar result. Zeroed
            // because GCC cannot tell that only gradient tiles read it.
            alignas(LANE_ALIGN) float gradient[3][TILE_SIZE] = {};
            if (bg.mode == BackgroundMode::Gradient)
            {
                for (uint32_t r = 0; r < TILE_SIZE; r += LANES)
                {
                    const real3 color = wide::background_gradient(
                        real3(bg.top.x, bg.top.y, bg.top.z), real3(bg.bottom.x, bg.bottom.y, bg.bottom.z),
                        simd::to_f32(simd::lane_indices() + static_cast<int32_t>(tile.y + r)),
                        f32v(static_cast<float>(f.height))
                    );
                    simd::store(gradient[0] + r, color.x);
                    simd::store(gradient[1] + r, color.y);
                    simd::store(gradient[2] + r, color.z);
                }
            }
            for (uint32_t y = tile.y; y < end_y; ++y)
            {
                real3 back = solid;
                if (bg.mode == BackgroundMode::Gradient)
                {
                    const uint32_t r = y - tile.y;
                    back = real3(f32v(gradient[0][r]), f32v(gradient[1][r]), f32v(gradient[2][r]));
                }
                // Only the Direct instantiation writes through it.
                // NOLINTNEXTLINE(misc-const-correctness)
                [[maybe_unused]] void *row =
                    f.output.encoded != nullptr
                        ? static_cast<void *>(f.output.encoded + (size_t{ y } * f.output.width))
                        : static_cast<void *>(f.output.pixels + (size_t{ y } * f.output.stride));
                bool have_empty = false;
                // The row's empty run once computed: its pixels when Direct, else its samples.
                std::conditional_t<Direct, i32v, Composited> cached_empty{};
                for (uint32_t x0 = tile.x; x0 < end_x; x0 += LANES)
                {
                    const size_t offset = (size_t{ y - tile.y } * TILE_SIZE) + (x0 - tile.x);
                    const simd::u32v ids = simd::loadu(tile.instance + offset);
                    const m32v hit = ids != simd::u32v(NO_GEOMETRY);
                    const m32v covered = hit & (ids != simd::u32v(GROUND_INSTANCE));
                    const bool empty = !tinted && simd::bitmask(hit) == 0;
                    if constexpr (Direct)
                    {
                        i32v run;
                        if (empty && !sampled && !wired && f.output.noise == nullptr)
                        {
                            if (!have_empty)
                            {
                                cached_empty = encode_composited(
                                    f, x0, y, composite_values(f, empty_radiance, real3(1.0f), false, back, nullptr)
                                );
                                have_empty = true;
                            }
                            run = cached_empty;
                        }
                        else
                        {
                            run = encode_composited(
                                f, x0, y,
                                composite_run(
                                    f, radiance, offset, x0, y, covered, hit, empty, sampled, tinted, empty_radiance,
                                    back
                                )
                            );
                        }
                        simd::store(pixels, run);
                        // A constant size for full runs keeps the copy a vector move.
                        uint8_t *out = static_cast<uint8_t *>(row) + (size_t{ x0 } * 4);
                        if (end_x - x0 >= LANES)
                        {
                            std::memcpy(out, pixels, sizeof pixels);
                        }
                        else
                        {
                            std::memcpy(out, pixels, size_t{ end_x - x0 } * sizeof(int32_t));
                        }
                    }
                    else
                    {
                        Composited c;
                        if (empty && !sampled && !wired)
                        {
                            if (!have_empty)
                            {
                                cached_empty = composite_values(f, empty_radiance, real3(1.0f), false, back, nullptr);
                                have_empty = true;
                            }
                            c = cached_empty;
                        }
                        else
                        {
                            c = composite_run(
                                f, radiance, offset, x0, y, covered, hit, empty, sampled, tinted, empty_radiance, back
                            );
                        }
                        simd::storeu(radiance.r + offset, c.color.x);
                        simd::storeu(radiance.g + offset, c.color.y);
                        simd::storeu(radiance.b + offset, c.color.z);
                        if (transparent)
                        {
                            simd::storeu(radiance.tr + offset, c.alpha);
                        }
                    }
                }
            }
        }
    } // namespace

    void composite_tile(const ShadeFrame &f, const TileJob &tile, const TileRadiance &radiance) noexcept
    {
        if (f.output.supersample == 1 && f.output.alpha == nullptr)
        {
            composite<true>(f, tile, radiance);
        }
        else
        {
            composite<false>(f, tile, radiance);
        }
    }

    // Each bucket's code at its start and, where the code at its end differs, the first offset
    // with the higher code by bisection, which needs the encode not to decrease within a bucket.
    // tests/render/test_cpu_shading.cpp checks the floats around every code boundary.
    void fill_encode_table(int32_t *table) noexcept
    {
        constexpr auto floor_bits = std::bit_cast<int32_t>(ENCODE_FLOOR);
        constexpr int32_t bucket = 0x10000;
        const auto code_at = [](int32_t bits)
        { return static_cast<int32_t>(scalar::encode_unorm8(std::bit_cast<float>(bits))); };
        for (size_t b = 0; b < ENCODE_BUCKETS; ++b)
        {
            const int32_t first = floor_bits + (static_cast<int32_t>(b) * bucket);
            const int32_t code = code_at(first);
            int32_t next = bucket;
            if (b + 1 < ENCODE_BUCKETS && code_at(first + bucket - 1) != code)
            {
                int32_t below = first;
                int32_t above = first + bucket - 1;
                while (above - below > 1)
                {
                    const int32_t middle = below + ((above - below) / 2);
                    (code_at(middle) != code ? above : below) = middle;
                }
                next = above - first;
            }
            table[b] = static_cast<int32_t>((static_cast<uint32_t>(code) << 17U) | static_cast<uint32_t>(next));
        }
    }

    void environment_probe(const ShadeEnvironment &env, EnvironmentProbe probe, const SharedArrays &arrays) noexcept
    {
        for (size_t first = 0; first < arrays.count; first += LANES)
        {
            const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
            alignas(LANE_ALIGN) float in[4][LANES] = {};
            for (size_t c = 0; c < 4; ++c)
            {
                if (arrays.in[c] != nullptr)
                {
                    std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                }
            }
            const real3 d(simd::load(in[0]), simd::load(in[1]), simd::load(in[2]));
            alignas(LANE_ALIGN) float out[3][LANES] = {};
            switch (probe)
            {
            case EnvironmentProbe::EquirectUv:
            {
                f32v u;
                f32v v;
                environment::equirect_uv(d, u, v);
                simd::store(out[0], u);
                simd::store(out[1], v);
                break;
            }
            case EnvironmentProbe::EquirectRadiance:
            {
                f32v u;
                f32v v;
                environment::equirect_uv(d, u, v);
                const real3 r = environment::sample_equirect(env, u, v);
                simd::store(out[0], r.x);
                simd::store(out[1], r.y);
                simd::store(out[2], r.z);
                break;
            }
            case EnvironmentProbe::Cube:
            {
                const real3 r = environment::sample_cube(env, d, simd::load(in[3]));
                simd::store(out[0], r.x);
                simd::store(out[1], r.y);
                simd::store(out[2], r.z);
                break;
            }
            }
            for (size_t c = 0; c < 3; ++c)
            {
                if (arrays.out[c] != nullptr)
                {
                    std::memcpy(arrays.out[c] + first, out[c], count * sizeof(float));
                }
            }
        }
    }

    void texture_probe(const ShadeTexture &texture, const float *srgb, const SharedArrays &arrays) noexcept
    {
        ShadeSlot slot;
        slot.texture = &texture;
        for (size_t first = 0; first < arrays.count; first += LANES)
        {
            const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
            alignas(LANE_ALIGN) float in[6][LANES] = {};
            for (size_t c = 0; c < 6; ++c)
            {
                if (arrays.in[c] != nullptr)
                {
                    std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                }
            }
            const texture::Coords coords{ simd::load(in[0]), simd::load(in[1]), simd::load(in[2]),
                                          simd::load(in[3]), simd::load(in[4]), simd::load(in[5]) };
            const wide::real4 v = sample_slot(slot, coords, srgb != nullptr, srgb);
            alignas(LANE_ALIGN) float out[3][LANES] = {};
            simd::store(out[0], v.x);
            simd::store(out[1], v.y);
            simd::store(out[2], v.z);
            for (size_t c = 0; c < 3; ++c)
            {
                if (arrays.out[c] != nullptr)
                {
                    std::memcpy(arrays.out[c] + first, out[c], count * sizeof(float));
                }
            }
        }
    }

    void shadow_probe(const ShadeFrame &frame, uint32_t map, const SharedArrays &arrays) noexcept
    {
        for (size_t first = 0; first < arrays.count; first += LANES)
        {
            const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
            alignas(LANE_ALIGN) float in[9][LANES] = {};
            for (size_t c = 0; c < 9; ++c)
            {
                if (arrays.in[c] != nullptr)
                {
                    std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                }
            }
            const real3 p(simd::load(in[0]), simd::load(in[1]), simd::load(in[2]));
            const real3 n(simd::load(in[3]), simd::load(in[4]), simd::load(in[5]));
            const real3 l(simd::load(in[6]), simd::load(in[7]), simd::load(in[8]));
            alignas(LANE_ALIGN) float out[LANES] = {};
            simd::store(out, shadow_visibility(frame, frame.shadow_maps[map], p, n, wide::dot(n, l)));
            if (arrays.out[0] != nullptr)
            {
                std::memcpy(arrays.out[0] + first, out, count * sizeof(float));
            }
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
