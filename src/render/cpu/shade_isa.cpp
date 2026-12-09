// Opaque shading and the composite of one tile (PLAN 5.4 and 5.9), compiled once per CPU level
// like raster_isa.cpp; kernels_isa.cpp's table exports them. Every per-pixel value is computed 8
// lanes at a time from that lane's own triangle, so a pixel never depends on its neighbors.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
#include <intrin.h>
#endif

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

#include "src/render/cpu/texture_sample.h"

#include "src/render/cpu/environment_sample.h"
#include "src/render/cpu/shade_isa.h"

    namespace
    {
        using simd::f32x8;
        using simd::i32x8;
        using simd::m32x8;
        using wide::real3;

        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        alignas(32) constexpr int32_t lane_bit[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

        // The largest half float: HDR values are clamped to it before any store (PLAN 5.1).
        constexpr float MAX_HALF = 65504.0f;
        // The display color of covered pixels in styles not shaded yet, linear.
        constexpr float STAND_IN = 0.5f;

        // One triangle of a draw-instance, set up once for every pixel showing it: vertex
        // attributes in camera-relative world space and the homogeneous edge functions of its
        // clip-space vertices (PLAN 5.4.1).
        struct Triangle
        {
            // E_k(x, y) = edge[k] . (x, y, 1) at NDC (x, y); the perspective-correct barycentric
            // of vertex k is E_k / (E_0 + E_1 + E_2), behind the eye too.
            float edge[3][3];
            float position[3][3];
            // Normals point toward the viewer's side of the triangle: a back-facing surface's
            // are flipped here.
            float normal[3][3];
            float geometric[3];
            float color[3][3];
            float uv[CORE_SLOTS][3][2];
        };

        void cross3(const float a[3], const float b[3], float out[3]) noexcept
        {
            out[0] = (a[1] * b[2]) - (a[2] * b[1]);
            out[1] = (a[2] * b[0]) - (a[0] * b[2]);
            out[2] = (a[0] * b[1]) - (a[1] * b[0]);
        }

        float dot3(const float a[3], const float b[3]) noexcept
        {
            return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
        }

        float affine(const float row[4], const vec3 &p) noexcept
        {
            return (row[0] * p.x) + (row[1] * p.y) + (row[2] * p.z) + row[3];
        }

        // A hint to start loading the cache line at `p`. A compiler without one of these skips it.
        // GCC finds a function that does nothing but prefetch const and deletes calls to it, so
        // callers issue this directly rather than from a helper too large to inline early.
        void prefetch(const void *p) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(p);
#elif defined(_M_X64) || defined(_M_IX86)
            _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
#elif defined(_M_ARM64)
            __prefetch(p);
#else
            static_cast<void>(p);
#endif
        }

        void setup(const ShadeInstance &in, uint32_t primitive, Triangle &t) noexcept
        {
            const uint32_t *index = in.indices + (size_t{ primitive } * 3);
            float clip[3][3];
            for (size_t k = 0; k < 3; ++k)
            {
                const vec3 &p = in.positions[index[k]];
                for (size_t r = 0; r < 3; ++r)
                {
                    t.position[k][r] = affine(in.rows[r], p);
                }
                clip[k][0] = affine(in.clip_rows[0], p);
                clip[k][1] = affine(in.clip_rows[1], p);
                clip[k][2] = affine(in.clip_rows[3], p);
            }
            for (size_t k = 0; k < 3; ++k)
            {
                cross3(clip[(k + 1) % 3], clip[(k + 2) % 3], t.edge[k]);
            }
            // The determinant of the clip-space (x, y, w) vertices is positive when the triangle
            // winds counterclockwise in NDC, that is when its geometric normal (the camera-relative
            // cross product, which the cofactor normals agree with) faces the eye, for vertices
            // behind the eye too. Mirrored instances need no extra flip: their cofactor already
            // turns the normals along with the winding.
            const float sign = dot3(t.edge[0], clip[0]) < 0.0f ? -1.0f : 1.0f;
            float e1[3];
            float e2[3];
            for (size_t r = 0; r < 3; ++r)
            {
                e1[r] = t.position[1][r] - t.position[0][r];
                e2[r] = t.position[2][r] - t.position[0][r];
            }
            cross3(e1, e2, t.geometric);
            t.geometric[0] *= sign;
            t.geometric[1] *= sign;
            t.geometric[2] *= sign;
            for (size_t k = 0; k < 3; ++k)
            {
                if (in.normals == nullptr)
                {
                    std::memcpy(t.normal[k], t.geometric, sizeof(t.geometric));
                    continue;
                }
                const vec3 &n = in.normals[index[k]];
                for (size_t r = 0; r < 3; ++r)
                {
                    const float *row = in.normal_rows[r];
                    t.normal[k][r] = sign * ((row[0] * n.x) + (row[1] * n.y) + (row[2] * n.z));
                }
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
            for (size_t s = 0; s < CORE_SLOTS; ++s)
            {
                for (size_t k = 0; k < 3; ++k)
                {
                    const vec2 uv = in.uvs[s] != nullptr ? in.uvs[s][index[k]] : vec2{};
                    t.uv[s][k][0] = uv.x;
                    t.uv[s][k][1] = uv.y;
                }
            }
        }

        // The triangles of a run's eight pixels, one per lane. Interpolated attributes are
        // indexed [component][vertex][lane], as Barycentrics::at reads them.
        struct Lanes
        {
            alignas(32) float edge[3][3][8];
            alignas(32) float position[3][3][8];
            alignas(32) float normal[3][3][8];
            alignas(32) float geometric[3][8];
            alignas(32) float color[3][3][8];
            alignas(32) float uv[CORE_SLOTS][3][2][8];
        };

        void put(Lanes &l, size_t lane, const Triangle &t) noexcept
        {
            for (size_t k = 0; k < 3; ++k)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    l.edge[k][c][lane] = t.edge[k][c];
                    l.position[c][k][lane] = t.position[k][c];
                    l.normal[c][k][lane] = t.normal[k][c];
                    l.color[c][k][lane] = t.color[k][c];
                }
                l.geometric[k][lane] = t.geometric[k];
            }
            for (size_t s = 0; s < CORE_SLOTS; ++s)
            {
                for (size_t k = 0; k < 3; ++k)
                {
                    l.uv[s][k][0][lane] = t.uv[s][k][0];
                    l.uv[s][k][1][lane] = t.uv[s][k][1];
                }
            }
        }

        real3 lanes3(const float (&v)[3][8]) noexcept
        {
            return { simd::load(v[0]), simd::load(v[1]), simd::load(v[2]) };
        }

        // Perspective-correct barycentrics at the pixel centers and their derivatives per pixel
        // step, from the homogeneous edge functions.
        struct Barycentrics
        {
            f32x8 b[3];
            f32x8 dx[3];
            f32x8 dy[3];

            [[nodiscard]] f32x8 at(const float (&v)[3][8]) const noexcept
            {
                return (b[0] * simd::load(v[0])) + (b[1] * simd::load(v[1])) + (b[2] * simd::load(v[2]));
            }
        };

        Barycentrics barycentrics(const Lanes &l, const f32x8 &px, const f32x8 &py, float ndc_x, float ndc_y) noexcept
        {
            Barycentrics out;
            f32x8 e[3];
            f32x8 cx[3];
            f32x8 cy[3];
            for (size_t k = 0; k < 3; ++k)
            {
                cx[k] = simd::load(l.edge[k][0]);
                cy[k] = simd::load(l.edge[k][1]);
                e[k] = (cx[k] * px) + (cy[k] * py) + simd::load(l.edge[k][2]);
            }
            const f32x8 sum = e[0] + e[1] + e[2];
            const f32x8 sum_x = cx[0] + cx[1] + cx[2];
            const f32x8 sum_y = cy[0] + cy[1] + cy[2];
            // A pixel center on the triangle's horizon line (a sum of 0) cannot be covered; the
            // centroid keeps it finite should the snapped raster cover it anyway.
            const m32x8 finite = sum != 0.0f;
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

        // The slot's coordinates through its transform, v-up to the image's t-down.
        texture::Coords slot_coords(const ShadeSlot &slot, const Barycentrics &bc, const float (&uv)[3][2][8]) noexcept
        {
            f32x8 u(0.0f);
            f32x8 v(0.0f);
            f32x8 du_dx(0.0f);
            f32x8 dv_dx(0.0f);
            f32x8 du_dy(0.0f);
            f32x8 dv_dy(0.0f);
            for (size_t k = 0; k < 3; ++k)
            {
                const f32x8 uk = simd::load(uv[k][0]);
                const f32x8 vk = simd::load(uv[k][1]);
                u = u + (bc.b[k] * uk);
                v = v + (bc.b[k] * vk);
                du_dx = du_dx + (bc.dx[k] * uk);
                dv_dx = dv_dx + (bc.dx[k] * vk);
                du_dy = du_dy + (bc.dy[k] * uk);
                dv_dy = dv_dy + (bc.dy[k] * vk);
            }
            const float *t = slot.transform;
            texture::Coords c;
            c.s = (u * t[0]) + (v * t[1]) + t[2];
            c.t = 1.0f - ((u * t[3]) + (v * t[4]) + t[5]);
            c.ds_dx = (du_dx * t[0]) + (dv_dx * t[1]);
            c.dt_dx = -((du_dx * t[3]) + (dv_dx * t[4]));
            c.ds_dy = (du_dy * t[0]) + (dv_dy * t[1]);
            c.dt_dy = -((du_dy * t[3]) + (dv_dy * t[4]));
            return c;
        }

        // The texture of `slot` at `c`; `srgb` decodes RGBA8 color through the table first, as
        // the GPU's sRGB views do. 16-bit images read as sRGB were decoded to linear by prep.
        wide::real4 sample_slot(const ShadeSlot &slot, const texture::Coords &c, bool srgb, const float *table) noexcept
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

        f32x8 channel_of(const wide::real4 &v, prep::Channel channel) noexcept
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

        // The metallic-roughness inputs of PLAN 5.4.2.
        struct Surface
        {
            real3 base_color;
            f32x8 metallic;
            f32x8 roughness;
            f32x8 ior;
            real3 emissive;
        };

        Surface evaluate(const ShadeMaterial &m, const Barycentrics &bc, const Lanes &l, const float *srgb) noexcept
        {
            Surface s;
            s.base_color = real3(m.base_color[0], m.base_color[1], m.base_color[2]);
            s.metallic = f32x8(m.metallic);
            s.roughness = f32x8(m.roughness);
            s.ior = f32x8(m.ior);
            s.emissive = real3(m.emissive[0], m.emissive[1], m.emissive[2]);
            // TODO(4.2): specular-glossiness materials take F0 from `specular` here; until then
            // they shade as metallic-roughness from their diffuse color and 1 - glossiness.
            // TODO(5.2): look.textures off skips the samples below.
            const auto slot = [&m](CoreSlot k) -> const ShadeSlot & { return m.slots[static_cast<size_t>(k)]; };
            const auto uv = [&l](CoreSlot k) -> const float(&)[3][2][8] { return l.uv[static_cast<size_t>(k)]; };
            if (slot(CoreSlot::BaseColor).texture != nullptr)
            {
                const ShadeSlot &base = slot(CoreSlot::BaseColor);
                const wide::real4 texel = sample_slot(base, slot_coords(base, bc, uv(CoreSlot::BaseColor)), true, srgb);
                s.base_color = s.base_color * real3(texel.x, texel.y, texel.z);
            }
            s.base_color = s.base_color * real3(bc.at(l.color[0]), bc.at(l.color[1]), bc.at(l.color[2]));
            const ShadeSlot &metal = slot(CoreSlot::Metallic);
            const ShadeSlot &rough = slot(CoreSlot::Roughness);
            if (m.packed_metallic_roughness)
            {
                const wide::real4 texel =
                    sample_slot(metal, slot_coords(metal, bc, uv(CoreSlot::Metallic)), false, srgb);
                s.metallic = s.metallic * channel_of(texel, metal.channel);
                s.roughness = s.roughness * channel_of(texel, rough.channel);
            }
            else
            {
                if (metal.texture != nullptr)
                {
                    const wide::real4 texel =
                        sample_slot(metal, slot_coords(metal, bc, uv(CoreSlot::Metallic)), false, srgb);
                    s.metallic = s.metallic * channel_of(texel, metal.channel);
                }
                if (rough.texture != nullptr)
                {
                    const wide::real4 texel =
                        sample_slot(rough, slot_coords(rough, bc, uv(CoreSlot::Roughness)), false, srgb);
                    s.roughness = s.roughness * channel_of(texel, rough.channel);
                }
            }
            if (slot(CoreSlot::Emissive).texture != nullptr)
            {
                const ShadeSlot &glow = slot(CoreSlot::Emissive);
                const wide::real4 texel = sample_slot(glow, slot_coords(glow, bc, uv(CoreSlot::Emissive)), true, srgb);
                s.emissive = s.emissive * real3(texel.x, texel.y, texel.z);
            }
            return s;
        }

        Surface merge(const m32x8 &m, const Surface &a, const Surface &b) noexcept
        {
            return { wide::select(m, a.base_color, b.base_color), simd::select(m, a.metallic, b.metallic),
                     simd::select(m, a.roughness, b.roughness), simd::select(m, a.ior, b.ior),
                     wide::select(m, a.emissive, b.emissive) };
        }

        real3 broadcast(const float v[3]) noexcept
        {
            return { f32x8(v[0]), f32x8(v[1]), f32x8(v[2]) };
        }

        // The frame's punctual lights (PLAN 5.4.4); ambient lights light the diffuse albedo only.
        real3 direct_light(
            const ShadeFrame &f, const Surface &s, const real3 &n, const real3 &v, const real3 &p, const f32x8 &n_dot_v
        ) noexcept
        {
            real3 sum(0.0f);
            for (size_t i = 0; i < f.light_count; ++i)
            {
                const ShadeLight &light = f.lights[i];
                const real3 radiance = broadcast(light.radiance);
                if (light.type == frame::LightType::Ambient)
                {
                    sum = sum + (radiance * s.base_color * (1.0f - s.metallic));
                    continue;
                }
                const real3 travel = broadcast(light.direction);
                real3 l = -travel;
                f32x8 falloff(1.0f);
                if (light.type != frame::LightType::Directional)
                {
                    const real3 to_light = broadcast(light.position) - p;
                    const f32x8 distance = wide::length(to_light);
                    l = to_light / simd::max(distance, f32x8(1e-20f));
                    if (light.has_attenuation)
                    {
                        falloff = wide::attenuation_falloff(distance, broadcast(light.attenuation));
                    }
                    else
                    {
                        falloff = wide::decay_falloff(distance, simd::u32x8(light.decay));
                    }
                    falloff = falloff * wide::range_window(distance, f32x8(light.range));
                    if (light.type == frame::LightType::Spot)
                    {
                        falloff =
                            falloff *
                            wide::spot_cone(wide::dot(travel, -l), f32x8(light.cos_outer), f32x8(light.cos_inner));
                    }
                }
                const real3 h = wide::normalize(l + v);
                const f32x8 n_dot_l = wide::saturate(wide::dot(n, l));
                const f32x8 n_dot_h = wide::saturate(wide::dot(n, h));
                const f32x8 v_dot_h = wide::saturate(wide::dot(v, h));
                const real3 reflected =
                    wide::brdf_direct(s.base_color, s.metallic, s.roughness, s.ior, n_dot_l, n_dot_v, n_dot_h, v_dot_h);
                // TODO(4.4): the light's shadow map scales its falloff when look.shadows is on.
                sum = sum + (reflected * radiance * falloff);
            }
            return sum;
        }

        real3 rotate(const float rows[3][3], const real3 &d) noexcept
        {
            return { (d.x * rows[0][0]) + (d.y * rows[0][1]) + (d.z * rows[0][2]),
                     (d.x * rows[1][0]) + (d.y * rows[1][1]) + (d.z * rows[1][2]),
                     (d.x * rows[2][0]) + (d.y * rows[2][1]) + (d.z * rows[2][2]) };
        }

        // Split-sum specular and SH diffuse from the frame's environment (PLAN 5.4.3).
        real3 image_light(
            const ShadeFrame &f, const Surface &s, const real3 &n, const real3 &v, const f32x8 &n_dot_v
        ) noexcept
        {
            const ShadeEnvironment &env = *f.environment;
            // The roughness alpha_of clamps to, which the table and the cube are read at.
            const f32x8 roughness = simd::max(s.roughness, f32x8(0.03f));
            const real3 reflected = (n * (2.0f * wide::dot(n, v))) - v;
            constexpr auto last_level = static_cast<float>(prep::SPECULAR_LEVELS - 1);
            const real3 prefiltered =
                environment::sample_cube(env, rotate(f.environment_rows, reflected), roughness * last_level);
            f32x8 scale;
            f32x8 bias;
            environment::brdf_lookup(f.brdf_table, f.brdf_size, n_dot_v, roughness, scale, bias);
            const wide::Sh9 sh = { broadcast(env.sh[0]), broadcast(env.sh[1]), broadcast(env.sh[2]),
                                   broadcast(env.sh[3]), broadcast(env.sh[4]), broadcast(env.sh[5]),
                                   broadcast(env.sh[6]), broadcast(env.sh[7]), broadcast(env.sh[8]) };
            const real3 irradiance = wide::sh_irradiance(sh, rotate(f.environment_rows, n));
            const f32x8 intensity(f.environment_intensity);
            // TODO(4.2, 4.5): the occlusion map, and ambient occlusion when look.ao is on, scale
            // this indirect light.
            return wide::ibl_radiance(
                s.base_color, s.metallic, roughness, s.ior, n_dot_v, scale, bias, prefiltered * intensity,
                irradiance * intensity
            );
        }

        // The radiance of the covered lanes of the run at render pixel (x0, y).
        real3 shade_run(
            const ShadeFrame &f,
            const TileJob &tile,
            size_t offset,
            uint32_t x0,
            uint32_t y,
            uint32_t covered,
            Lanes &lanes,
            std::array<uint64_t, 8> &lane_keys,
            Triangle &cached,
            uint64_t &cached_key
        ) noexcept
        {
            std::array<const ShadeMaterial *, 8> materials{};
            std::array<uint64_t, 8> keys{};
            uint32_t changed = 0;
            for (size_t i = 0; i < 8; ++i)
            {
                // Lanes without geometry repeat the first covered lane, so every lane holds a
                // finite triangle.
                const size_t from = (covered & (1u << i)) != 0 ? i : static_cast<size_t>(std::countr_zero(covered));
                const uint32_t instance = tile.instance[offset + from];
                const uint32_t primitive = tile.primitive[offset + from];
                keys[i] = (uint64_t{ instance } << 32U) | primitive;
                materials[i] = f.instances[instance].material;
                if (lane_keys[i] == keys[i])
                {
                    continue;
                }
                changed |= 1u << i;
                // Every vertex attribute setup() reads, so that the cache misses of the run's
                // triangles overlap instead of each setup waiting on its own.
                const ShadeInstance &in = f.instances[instance];
                const uint32_t *index = in.indices + (size_t{ primitive } * 3);
                for (size_t k = 0; k < 3; ++k)
                {
                    prefetch(in.positions + index[k]);
                    if (in.normals != nullptr)
                    {
                        prefetch(in.normals + index[k]);
                    }
                    if (in.colors != nullptr)
                    {
                        prefetch(in.colors + index[k]);
                    }
                    for (const vec2 *uvs : in.uvs)
                    {
                        if (uvs != nullptr)
                        {
                            prefetch(uvs + index[k]);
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
                    setup(f.instances[key >> 32U], static_cast<uint32_t>(key), cached);
                    cached_key = key;
                }
                put(lanes, i, cached);
                lane_keys[i] = key;
            }

            const f32x8 px =
                ((simd::to_f32(simd::load(lane_index) + static_cast<int32_t>(x0)) + 0.5f) * f.ndc_x) - 1.0f;
            const f32x8 py(1.0f - ((static_cast<float>(y) + 0.5f) * f.ndc_y));
            const Barycentrics bc = barycentrics(lanes, px, py, f.ndc_x, f.ndc_y);

            // Each distinct material evaluates for all lanes and keeps its own.
            Surface surface{};
            uint32_t pending = covered;
            const i32x8 bits = simd::load(lane_bit);
            while (pending != 0)
            {
                const ShadeMaterial *m = materials[static_cast<size_t>(std::countr_zero(pending))];
                uint32_t group = 0;
                for (uint32_t i = 0; i < 8; ++i)
                {
                    group |= materials[i] == m ? (pending & (1u << i)) : 0u;
                }
                const Surface s = evaluate(*m, bc, lanes, f.srgb_table);
                surface = merge((i32x8(static_cast<int32_t>(group)) & bits) != 0, s, surface);
                pending &= ~group;
            }

            const real3 p(bc.at(lanes.position[0]), bc.at(lanes.position[1]), bc.at(lanes.position[2]));
            const real3 interpolated(bc.at(lanes.normal[0]), bc.at(lanes.normal[1]), bc.at(lanes.normal[2]));
            const real3 geometric = wide::normalize(lanes3(lanes.geometric));
            const f32x8 squared = wide::dot(interpolated, interpolated);
            // TODO(4.2): normal maps perturb this normal.
            // TODO(5.2): look.flat_shading takes the geometric normal, and the back-face tint marks
            // back-facing pixels.
            const real3 n = wide::select(squared > 0.0f, interpolated * wide::rsqrt(squared), geometric);
            const real3 v = f.orthographic ? broadcast(f.toward_eye) : wide::normalize(-p);
            const f32x8 n_dot_v = wide::clamp(wide::dot(n, v), 1e-4f, 1.0f);

            // TODO(4.2): unlit materials return their base color here, without lighting.
            real3 radiance = surface.emissive + direct_light(f, surface, n, v, p, n_dot_v);
            if (f.image_light)
            {
                radiance = radiance + image_light(f, surface, n, v, n_dot_v);
            }
            // TODO(4.2): the lightmap layer's result hook multiplies the lit radiance here.
            return radiance;
        }

        // wide::encode_unorm8 by ShadeFrame::encode_table. NaN clamps to ENCODE_FLOOR and takes
        // code 0, as saturate gives it 0.
        i32x8 encode_unorm8(const int32_t *table, const f32x8 &display) noexcept
        {
            const f32x8 clamped = simd::min(simd::max(display, f32x8(ENCODE_FLOOR)), f32x8(1.0f));
            const i32x8 offset = simd::as_i32(clamped) - std::bit_cast<int32_t>(ENCODE_FLOOR);
            const i32x8 entry = simd::gather(table, offset >> 16);
            const i32x8 code = entry >> 17;
            return simd::select((offset & 0xffff) >= (entry & 0x1ffff), code + 1, code);
        }

        // A display color and alpha codes to RGBA8 pixels, one word each in memory order.
        i32x8 encode(const int32_t *table, const real3 &display, const i32x8 &alpha) noexcept
        {
            const i32x8 r = encode_unorm8(table, display.x);
            const i32x8 g = encode_unorm8(table, display.y);
            const i32x8 b = encode_unorm8(table, display.z);
            if constexpr (std::endian::native == std::endian::little)
            {
                return r | (g << 8) | (b << 16) | (alpha << 24);
            }
            else
            {
                return (r << 24) | (g << 16) | (b << 8) | alpha;
            }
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
                const f32x8 x = simd::min(c.x, simd::min(c.y, c.z));
                const f32x8 offset = simd::select(x < 0.08f, x - (6.25f * x * x), f32x8(0.04f));
                const real3 shifted = c - offset;
                const f32x8 peak = simd::max(shifted.x, simd::max(shifted.y, shifted.z));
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
    } // namespace

    void RASTERMINAL_KERNEL_CALL
    shade_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept
    {
        const uint32_t end_y = tile.y + TILE_SIZE < frame.height ? TILE_SIZE : frame.height - tile.y;
        // The triangle each lane of `lanes` holds and the last one set up, by (instance,
        // primitive) key; no pixel has the all-ones key.
        Lanes lanes{};
        std::array<uint64_t, 8> lane_keys{};
        lane_keys.fill(~uint64_t{ 0 });
        Triangle cached{};
        uint64_t cached_key = ~uint64_t{ 0 };
        for (uint32_t row = 0; row < end_y; ++row)
        {
            for (uint32_t column = 0; column < TILE_SIZE; column += 8)
            {
                const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                const m32x8 hit = simd::loadu(tile.instance + offset) != simd::u32x8(NO_GEOMETRY);
                const uint32_t covered = simd::bitmask(hit);
                // composite_tile reads no radiance for a run without geometry.
                if (covered == 0)
                {
                    continue;
                }
                real3 l(0.0f);
                if (!frame.stand_in)
                {
                    l = shade_run(
                        frame, tile, offset, tile.x + column, tile.y + row, covered, lanes, lane_keys, cached,
                        cached_key
                    );
                    // NaN becomes 0 before the clamp to the half range.
                    l = wide::select(hit, wide::min(wide::max(l, 0.0f), MAX_HALF), real3(0.0f));
                }
                simd::storeu(radiance.r + offset, l.x);
                simd::storeu(radiance.g + offset, l.y);
                simd::storeu(radiance.b + offset, l.z);
                simd::storeu(radiance.t + offset, simd::select(hit, f32x8(0.0f), f32x8(1.0f)));
            }
        }
    }

    namespace
    {
        // Tone mapping, the stand-in, the background blend and the encode of one run of eight
        // pixels.
        i32x8 finish_run(
            const ShadeFrame &f, const real3 &exposed, const f32x8 &t, const m32x8 &covered, const real3 &back
        ) noexcept
        {
            const Background &bg = f.background;
            real3 mapped = tone_map(bg.tone_mapper, exposed);
            if (f.stand_in)
            {
                mapped = wide::select(covered, real3(STAND_IN), mapped);
            }
            if (bg.mode == BackgroundMode::Transparent)
            {
                // Premultiplied P and alpha = max(1 - mean(T), max(P)), stored straight.
                const f32x8 alpha = simd::max(1.0f - t, simd::max(mapped.x, simd::max(mapped.y, mapped.z)));
                const m32x8 visible = alpha >= (1.0f / 255.0f);
                const f32x8 divisor = simd::select(visible, alpha, f32x8(1.0f));
                const i32x8 alpha_codes = simd::trunc_to_i32(
                    simd::select(visible, wide::floor((wide::saturate(alpha) * 255.0f) + 0.5f), f32x8(0.0f))
                );
                return encode(f.encode_table, wide::select(visible, mapped / divisor, real3(0.0f)), alpha_codes);
            }
            // TODO(4.6): look.dither dithers the display color before encoding.
            // TODO(5.2): edges and the overlay draw over the composite.
            return encode(f.encode_table, wide::display_color(mapped, real3(t), back), i32x8(255));
        }

        // One run that holds geometry or shows the environment.
        i32x8 composite_run(
            const ShadeFrame &f,
            const TileRadiance &radiance,
            size_t offset,
            uint32_t x0,
            uint32_t y,
            const m32x8 &covered,
            bool empty,
            bool sampled,
            const real3 &empty_radiance,
            const real3 &back
        ) noexcept
        {
            const Background &bg = f.background;
            real3 exposed = empty_radiance;
            f32x8 t(1.0f);
            if (!empty)
            {
                exposed = real3(
                              simd::loadu(radiance.r + offset), simd::loadu(radiance.g + offset),
                              simd::loadu(radiance.b + offset)
                          ) *
                          f.exposure;
                t = simd::loadu(radiance.t + offset);
            }
            if (sampled && !simd::all(covered))
            {
                // The environment shows through empty pixels as radiance, with T = 0.
                const f32x8 column = simd::to_f32(simd::load(lane_index) + static_cast<int32_t>(x0)) + 0.5f;
                const f32x8 row_center(static_cast<float>(y) + 0.5f);
                const real3 d(
                    (column * bg.ray_x.x) + (row_center * bg.ray_y.x) + bg.ray_origin.x,
                    (column * bg.ray_x.y) + (row_center * bg.ray_y.y) + bg.ray_origin.y,
                    (column * bg.ray_x.z) + (row_center * bg.ray_y.z) + bg.ray_origin.z
                );
                real3 sky;
                if (bg.source == EnvironmentSource::Equirect)
                {
                    f32x8 u;
                    f32x8 v;
                    environment::equirect_uv(d, u, v);
                    sky = environment::sample_equirect(*f.environment, u, v);
                }
                else
                {
                    sky = environment::sample_cube(*f.environment, d, f32x8(0.0f));
                }
                exposed = wide::select(covered, exposed, sky * bg.scale);
                t = simd::select(covered, t, f32x8(0.0f));
            }
            // TODO(4.7): the supersampling resolve, and FXAA when look.fxaa is on.
            return finish_run(f, exposed, t, covered, back);
        }
    } // namespace

    // The composite of PLAN 5.9. A run without geometry holds no radiance (shade_tile skips it):
    // it is black with full transmittance. Outside the environment background every such run of a
    // row gives the same pixels, computed once per row by the same finish_run.
    void RASTERMINAL_KERNEL_CALL
    composite_tile(const ShadeFrame &f, const TileJob &tile, const TileRadiance &radiance) noexcept
    {
        const Background &bg = f.background;
        const bool sampled =
            bg.mode == BackgroundMode::Environment && bg.source != EnvironmentSource::None && f.environment != nullptr;
        const real3 empty_radiance = real3(0.0f) * f.exposure;
        real3 solid(0.0f);
        if (bg.mode == BackgroundMode::Color)
        {
            solid = wide::background_color(real3(bg.top.x, bg.top.y, bg.top.z));
        }
        const uint32_t end_x = tile.x + TILE_SIZE < f.width ? tile.x + TILE_SIZE : f.width;
        const uint32_t end_y = tile.y + TILE_SIZE < f.height ? tile.y + TILE_SIZE : f.height;
        alignas(32) int32_t pixels[8];
        // The gradient of the tile's rows, eight at a time: a lane gives the scalar result.
        alignas(32) float gradient[3][TILE_SIZE];
        if (bg.mode == BackgroundMode::Gradient)
        {
            for (uint32_t r = 0; r < TILE_SIZE; r += 8)
            {
                const real3 color = wide::background_gradient(
                    real3(bg.top.x, bg.top.y, bg.top.z), real3(bg.bottom.x, bg.bottom.y, bg.bottom.z),
                    simd::to_f32(simd::load(lane_index) + static_cast<int32_t>(tile.y + r)),
                    f32x8(static_cast<float>(f.height))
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
                back = real3(f32x8(gradient[0][r]), f32x8(gradient[1][r]), f32x8(gradient[2][r]));
            }
            uint8_t *row = f.pixels + (size_t{ y } * f.stride);
            bool have_empty = false;
            i32x8 empty_run(0);
            for (uint32_t x0 = tile.x; x0 < end_x; x0 += 8)
            {
                const size_t offset = (size_t{ y - tile.y } * TILE_SIZE) + (x0 - tile.x);
                const m32x8 covered = simd::loadu(tile.instance + offset) != simd::u32x8(NO_GEOMETRY);
                const bool empty = simd::bitmask(covered) == 0;
                i32x8 run;
                if (empty && !sampled)
                {
                    if (!have_empty)
                    {
                        empty_run = finish_run(f, empty_radiance, f32x8(1.0f), covered, back);
                        have_empty = true;
                    }
                    run = empty_run;
                }
                else
                {
                    run = composite_run(f, radiance, offset, x0, y, covered, empty, sampled, empty_radiance, back);
                }
                simd::store(pixels, run);
                // A constant size for full runs keeps the copy a vector move.
                uint8_t *out = row + (size_t{ x0 } * 4);
                if (end_x - x0 >= 8)
                {
                    std::memcpy(out, pixels, sizeof pixels);
                }
                else
                {
                    std::memcpy(out, pixels, size_t{ end_x - x0 } * sizeof(int32_t));
                }
            }
        }
    }

    // Each bucket's code at its start and, where the code at its end differs, the first offset
    // with the higher code by bisection, which needs the encode not to decrease within a bucket.
    // tests/render/test_cpu_shading.cpp checks the floats around every code boundary.
    void RASTERMINAL_KERNEL_CALL fill_encode_table(int32_t *table) noexcept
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

    void RASTERMINAL_KERNEL_CALL
    environment_probe(const ShadeEnvironment &env, EnvironmentProbe probe, const SharedArrays &arrays) noexcept
    {
        for (size_t first = 0; first < arrays.count; first += 8)
        {
            const size_t count = arrays.count - first < 8 ? arrays.count - first : 8;
            alignas(32) float in[4][8] = {};
            for (size_t c = 0; c < 4; ++c)
            {
                if (arrays.in[c] != nullptr)
                {
                    std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                }
            }
            const real3 d(simd::load(in[0]), simd::load(in[1]), simd::load(in[2]));
            alignas(32) float out[3][8] = {};
            switch (probe)
            {
            case EnvironmentProbe::EquirectUv:
            {
                f32x8 u;
                f32x8 v;
                environment::equirect_uv(d, u, v);
                simd::store(out[0], u);
                simd::store(out[1], v);
                break;
            }
            case EnvironmentProbe::EquirectRadiance:
            {
                f32x8 u;
                f32x8 v;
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

    void RASTERMINAL_KERNEL_CALL
    texture_probe(const ShadeTexture &texture, const float *srgb, const SharedArrays &arrays) noexcept
    {
        ShadeSlot slot;
        slot.texture = &texture;
        for (size_t first = 0; first < arrays.count; first += 8)
        {
            const size_t count = arrays.count - first < 8 ? arrays.count - first : 8;
            alignas(32) float in[6][8] = {};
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
            alignas(32) float out[3][8] = {};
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
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
