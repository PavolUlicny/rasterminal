#pragma once

// One scene with every kind of surface the renderer tells apart: textures of each texel format and
// of different sizes in one material, normal maps, masks, every blend mode, transmission with and
// without a volume, the other layers, vertex colors, a mirrored instance, points and lines, over a
// wall that the glass shows. Tests render it to compare two ways of drawing the same frame.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/environments.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace mixed_scene
{
    inline constexpr float YFOV = 1.0f;
    inline constexpr float ZNEAR = 0.01f;

    struct Object
    {
        uint32_t mesh = 0;
        uint32_t material = 0;
        frame::InstanceTransform transform;
        bool mirrored = false;
    };

    struct Scene
    {
        prep::PreparedScene prepared;
        std::vector<Object> objects;
    };

    // An image of `width` by `height` texels with its mips. `texel(u, v)` gives RGBA in [0, 1] at a
    // texel's center.
    template <class Texel>
    prep::PreparedImage image_of(uint32_t width, uint32_t height, prep::TexelFormat format, bool srgb, Texel texel)
    {
        prep::PreparedImage image;
        image.format = format;
        image.srgb = srgb;
        image.linear = !srgb;
        uint32_t w = width;
        uint32_t h = height;
        while (true)
        {
            image.levels.push_back({ w, h, image.texels.size() });
            for (uint32_t y = 0; y < h; ++y)
            {
                for (uint32_t x = 0; x < w; ++x)
                {
                    const std::array<double, 4> color = texel((x + 0.5) / w, (y + 0.5) / h);
                    for (const double c : color)
                    {
                        if (format == prep::TexelFormat::RGBA8)
                        {
                            image.texels.push_back(static_cast<uint8_t>(std::lround(c * 255.0)));
                        }
                        else
                        {
                            const auto wide = static_cast<uint16_t>(std::lround(c * 65535.0));
                            std::array<uint8_t, 2> bytes{};
                            std::memcpy(bytes.data(), &wide, sizeof(wide));
                            image.texels.insert(image.texels.end(), bytes.begin(), bytes.end());
                        }
                    }
                }
            }
            if (w == 1 && h == 1)
            {
                break;
            }
            w = std::max(w / 2, 1u);
            h = std::max(h / 2, 1u);
        }
        if (format == prep::TexelFormat::RGBA8)
        {
            image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        }
        return image;
    }

    inline uint32_t add_texture(prep::PreparedScene &scene, prep::PreparedImage image, prep::Sampler sampler = {})
    {
        scene.images.push_back(std::move(image));
        scene.samplers.push_back(sampler);
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        return static_cast<uint32_t>(scene.textures.size() - 1);
    }

    inline prep::TextureSlot slot(uint32_t texture, prep::Channel channel = prep::Channel::R)
    {
        prep::TextureSlot s;
        s.texture = texture;
        s.channel = static_cast<uint32_t>(channel);
        return s;
    }

    // Outlines of quads as edges, for primitives whose triangles come in pairs (a, b, c), (a, c, d).
    inline void quad_masks(prep::PreparedPrimitive &p)
    {
        for (size_t t = 0; t < p.indices.size() / 3; ++t)
        {
            p.edge_masks.push_back(t % 2 == 0 ? 0b011011 : 0b110110);
        }
    }

    inline uint32_t add_mesh(prep::PreparedScene &scene, prep::PreparedPrimitive p)
    {
        p.vertex_count = p.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        scene.meshes.push_back(std::move(mesh));
        return static_cast<uint32_t>(scene.meshes.size() - 1);
    }

    // A unit sphere with UVs, tangents and vertex colors.
    inline prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        constexpr double pi = std::numbers::pi;
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = pi * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * pi * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
                p.tangents.emplace_back(
                    static_cast<float>(-std::sin(phi)), 0.0f, static_cast<float>(-std::cos(phi)), 1.0f
                );
                p.uvs[0].emplace_back(
                    2.0f * static_cast<float>(s) / static_cast<float>(segments),
                    1.0f - (static_cast<float>(r) / static_cast<float>(rings))
                );
                p.colors.push_back({ static_cast<uint16_t>(65535 * r / rings),
                                     static_cast<uint16_t>(65535 * s / segments), 40000, 65535 });
            }
        }
        const uint32_t row = segments + 1;
        for (uint32_t r = 0; r < rings; ++r)
        {
            for (uint32_t s = 0; s < segments; ++s)
            {
                const uint32_t a = (r * row) + s;
                const uint32_t b = a + row;
                p.indices.insert(p.indices.end(), { a, b, b + 1, a, b + 1, a + 1 });
            }
        }
        quad_masks(p);
        return p;
    }

    // A square in the plane z = 0 facing +Z, one unit each way, with UVs over [0, 1] and tangents.
    inline prep::PreparedPrimitive square()
    {
        prep::PreparedPrimitive p;
        p.positions = { { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 1.0f, 1.0f, 0.0f }, { -1.0f, 1.0f, 0.0f } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        quad_masks(p);
        return p;
    }

    // Scaled by (sx, sy, sz), then turned by `yaw` about +Y, then moved to (x, y, z).
    inline frame::InstanceTransform placed(vec3 scale, float yaw, vec3 at)
    {
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);
        frame::InstanceTransform t;
        t.rows = { vec4{ c * scale.x, 0.0f, s * scale.z, at.x }, vec4{ 0.0f, scale.y, 0.0f, at.y },
                   vec4{ -s * scale.x, 0.0f, c * scale.z, at.z } };
        return t;
    }

    inline prep::Material lit(vec3 base, float roughness = 0.4f, float metallic = 0.0f)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, 1.0f };
        m.roughness = roughness;
        m.metallic = metallic;
        m.double_sided = false;
        return m;
    }

    inline prep::Material blended(vec3 base, float opacity, prep::BlendMode mode)
    {
        prep::Material m = lit(base);
        m.base_color.w = opacity;
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = mode;
        return m;
    }

    inline Scene build(platform::ThreadPool &pool)
    {
        Scene out;
        prep::PreparedScene &scene = out.prepared;
        const auto waves = [](double a, double b) { return 0.5 + (0.45 * std::sin((a * 23.0) + (b * 9.0))); };
        const uint32_t color = add_texture(
            scene, image_of(
                       64, 64, prep::TexelFormat::RGBA8, true, [&](double u, double v)
                       { return std::array<double, 4>{ waves(u, v), waves(v, u), 0.6, waves(u + 0.3, -v) }; }
                   )
        );
        const uint32_t leaf = add_texture(
            scene, image_of(
                       32, 32, prep::TexelFormat::RGBA8, true,
                       [&](double u, double v)
                       {
                           const bool hole = std::hypot(u - 0.5, v - 0.5) < 0.3;
                           return std::array<double, 4>{ 0.3, waves(u, v), 0.2, hole ? 0.0 : 1.0 };
                       }
                   )
        );
        // Not square, so this material's textures differ in size under one UV set.
        const uint32_t bumps = add_texture(
            scene, image_of(
                       48, 16, prep::TexelFormat::RGBA8, false,
                       [](double u, double v)
                       {
                           const double x = 0.35 * std::sin(u * 31.0);
                           const double y = 0.35 * std::cos(v * 17.0);
                           return std::array<double, 4>{ 0.5 + (0.5 * x), 0.5 + (0.5 * y),
                                                         0.5 + (0.5 * std::sqrt(1.0 - (x * x) - (y * y))), 1.0 };
                       }
                   )
        );
        prep::Sampler nearest;
        nearest.mag = prep::Filter::Nearest;
        nearest.min = prep::Filter::Nearest;
        nearest.wrap_u = prep::Wrap::MirroredRepeat;
        nearest.wrap_v = prep::Wrap::ClampToEdge;
        const uint32_t rough = add_texture(
            scene,
            image_of(
                16, 16, prep::TexelFormat::RGBA8, false,
                [&](double u, double v) { return std::array<double, 4>{ waves(u, u), waves(u, v), waves(v, v), 1.0 }; }
            ),
            nearest
        );
        const uint32_t deep = add_texture(
            scene, image_of(
                       32, 32, prep::TexelFormat::RGBA16, false,
                       [&](double u, double v) { return std::array<double, 4>{ waves(v, u), 0.4, waves(u, v), 1.0 }; }
                   )
        );

        prep::Material mapped = lit({ 0.9f, 0.8f, 0.7f }, 0.8f, 0.7f);
        mapped.base_color_texture = slot(color);
        mapped.normal_texture = slot(bumps);
        mapped.roughness_texture = slot(rough, prep::Channel::G);
        mapped.metallic_texture = slot(rough, prep::Channel::B);
        mapped.occlusion_texture = slot(rough);
        prep::Material twin = mapped;
        twin.base_color = { 0.2f, 0.9f, 0.9f, 1.0f };
        twin.metallic = 0.1f;
        twin.emissive = { 0.05f, 0.0f, 0.1f };
        prep::Material wide = lit({ 1.0f, 1.0f, 1.0f }, 0.6f);
        wide.base_color_texture = slot(deep);
        prep::Material mask = lit({ 1.0f, 1.0f, 1.0f }, 0.9f);
        mask.base_color_texture = slot(leaf);
        mask.opacity_source = prep::OpacitySource::ColorAlpha;
        mask.alpha_class = prep::AlphaClass::Mask;
        mask.double_sided = true;
        prep::Material glossy = lit({ 0.4f, 0.1f, 0.1f }, 0.3f);
        glossy.specular_glossiness = true;
        glossy.specular = { 0.5f, 0.4f, 0.2f };
        glossy.specular_texture = slot(color);
        prep::Material lightmapped = lit({ 0.8f, 0.8f, 0.8f }, 1.0f);
        lightmapped.layer_mask = 1U << static_cast<uint32_t>(prep::Layer::Lightmap);
        lightmapped.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        render_test::append_block(scene.layer_table, prep::LightmapParams{ .texture = slot(leaf) });
        prep::Material satin = lit({ 0.2f, 0.3f, 0.7f }, 0.35f, 0.3f);
        render_test::add_layer(
            satin, prep::Layer::Specular,
            prep::SpecularParams{ .color_texture = slot(color),
                                  .weight_texture = slot(color, prep::Channel::A),
                                  .f0 = { 0.9f, 0.5f, 0.3f },
                                  .weight = 0.8f },
            scene
        );
        // Its normal map is the coat's alone, and glass has a coat too.
        prep::Material varnished = lit({ 0.5f, 0.2f, 0.1f }, 0.9f, 0.2f);
        render_test::add_layer(
            varnished, prep::Layer::Clearcoat,
            prep::ClearcoatParams{ .factor_texture = slot(rough),
                                   .roughness_texture = slot(rough, prep::Channel::G),
                                   .normal_texture = slot(bumps),
                                   .factor = 1.0f,
                                   .roughness = 0.5f,
                                   .f0 = 0.2f,
                                   .color = { 0.9f, 0.8f, 0.4f } },
            scene
        );
        prep::Material velvet = lit({ 0.3f, 0.05f, 0.1f }, 0.8f);
        render_test::add_layer(
            velvet, prep::Layer::Sheen,
            prep::SheenParams{ .color_texture = slot(color),
                               .roughness_texture = slot(color, prep::Channel::A),
                               .color = { 0.9f, 0.6f, 0.8f },
                               .roughness = 0.7f },
            scene
        );
        prep::Material oily = lit({ 0.6f, 0.5f, 0.4f }, 0.3f, 0.6f);
        render_test::add_layer(
            oily, prep::Layer::Iridescence,
            prep::IridescenceParams{ .factor_texture = slot(rough),
                                     .thickness_texture = slot(color, prep::Channel::A),
                                     .factor = 0.9f,
                                     .ior = 1.6f,
                                     .thickness_min = 100.0f,
                                     .thickness_max = 700.0f },
            scene
        );
        prep::Material brushed = lit({ 0.8f, 0.7f, 0.5f }, 0.4f, 1.0f);
        render_test::add_layer(
            brushed, prep::Layer::Anisotropy,
            prep::AnisotropyParams{ .texture = slot(rough, prep::Channel::B),
                                    .strength = 0.8f,
                                    .cosine = 0.6f,
                                    .sine = 0.8f,
                                    .directed = 1 },
            scene
        );
        prep::Material chalk = lit({ 0.8f, 0.7f, 0.6f }, 0.9f);
        render_test::add_layer(
            chalk, prep::Layer::DiffuseRoughness,
            prep::DiffuseRoughnessParams{ .texture = slot(rough, prep::Channel::G), .roughness = 1.0f }, scene
        );
        const prep::DiffuseTransmissionParams through = { .color_texture = slot(color),
                                                          .factor_texture = slot(color, prep::Channel::A),
                                                          .color = { 0.9f, 0.5f, 0.2f },
                                                          .factor = 0.8f };
        prep::Material leafy = lit({ 0.3f, 0.6f, 0.2f }, 0.7f);
        render_test::add_layer(leafy, prep::Layer::DiffuseTransmission, through, scene);
        prep::Material cup = render_test::with_volume(
            lit({ 0.9f, 0.9f, 0.8f }, 0.3f),
            { .thickness = 0.3f, .attenuation_distance = 0.5f, .attenuation_color = { 0.9f, 0.6f, 0.4f } }, scene
        );
        render_test::add_layer(cup, prep::Layer::DiffuseTransmission, through, scene);
        prep::Material plain = lit({ 0.6f, 0.6f, 0.6f }, 1.0f);
        plain.unlit = true;
        prep::Material textured_glass = blended({ 0.9f, 0.9f, 1.0f }, 0.8f, prep::BlendMode::Blend);
        textured_glass.base_color_texture = slot(color);
        textured_glass.opacity_source = prep::OpacitySource::ColorAlpha;
        prep::Material slab =
            render_test::transmissive(lit({ 0.8f, 1.0f, 0.9f }, 0.15f), 0.9f, prep::AlphaClass::Opaque, scene);
        slab = render_test::with_volume(
            slab, { .thickness = 0.7f, .attenuation_distance = 2.0f, .attenuation_color = { 0.5f, 0.9f, 0.8f } }, scene
        );
        prep::Material prism =
            render_test::transmissive(lit({ 1.0f, 1.0f, 1.0f }, 0.05f), 1.0f, prep::AlphaClass::Opaque, scene);
        prism = render_test::with_volume(prism, { .thickness = 0.8f }, scene);
        render_test::add_layer(prism, prep::Layer::Dispersion, prep::DispersionParams{ 8.0f }, scene);
        scene.transmission.dispersion = true;
        prep::Material coated_glass =
            render_test::transmissive(lit({ 0.9f, 0.9f, 1.0f }, 0.3f), 0.8f, prep::AlphaClass::Opaque, scene);
        render_test::add_layer(
            coated_glass, prep::Layer::Clearcoat, prep::ClearcoatParams{ .factor = 0.8f, .roughness = 0.1f }, scene
        );
        prep::Material cut_glass = lit({ 1.0f, 1.0f, 1.0f }, 0.5f);
        cut_glass.base_color_texture = slot(leaf);
        cut_glass.opacity_source = prep::OpacitySource::ColorAlpha;
        cut_glass = render_test::transmissive(cut_glass, 0.7f, prep::AlphaClass::Mask, scene);

        scene.materials = { lit({ 0.7f, 0.7f, 0.7f }) };
        const auto material = [&](const prep::Material &m)
        {
            scene.materials.push_back(m);
            return static_cast<uint32_t>(scene.materials.size() - 1);
        };
        const uint32_t ball = add_mesh(scene, sphere(16, 24));
        prep::PreparedPrimitive uncolored = sphere(16, 24);
        uncolored.colors.clear();
        const uint32_t bare_ball = add_mesh(scene, std::move(uncolored));
        const uint32_t pane = add_mesh(scene, square());
        prep::PreparedPrimitive cloud;
        cloud.topology = scene::Topology::Points;
        for (int i = 0; i < 40; ++i)
        {
            const float a = static_cast<float>(i) * 0.7f;
            cloud.positions.emplace_back(
                std::cos(a) * 0.9f, (static_cast<float>(i) / 20.0f) - 1.0f, std::sin(a) * 0.9f
            );
        }
        const uint32_t points = add_mesh(scene, std::move(cloud));
        prep::PreparedPrimitive web;
        web.topology = scene::Topology::Lines;
        for (uint32_t i = 0; i < 12; ++i)
        {
            const float a = static_cast<float>(i) * 0.52f;
            web.positions.emplace_back(std::cos(a), std::sin(a), 0.3f * std::sin(3.0f * a));
            web.indices.insert(web.indices.end(), { i, (i + 5) % 12 });
        }
        const uint32_t lines = add_mesh(scene, std::move(web));

        const auto put = [&](uint32_t mesh, uint32_t m, vec3 scale, float yaw, vec3 at, bool mirrored = false)
        { out.objects.push_back({ mesh, m, placed(scale, yaw, at), mirrored }); };
        const vec3 round = { 0.6f, 0.6f, 0.6f };
        const uint32_t on_mapped = material(mapped);
        const uint32_t on_twin = material(twin);
        const uint32_t on_leaf = material(leafy);
        // The wall, in two materials that differ only in values, and a floor of objects before it.
        put(pane, on_mapped, { 3.0f, 3.0f, 1.0f }, 0.0f, { -3.0f, 0.5f, -8.0f });
        put(pane, on_twin, { 3.0f, 3.0f, 1.0f }, 0.0f, { 3.0f, 0.5f, -8.0f });
        put(ball, on_mapped, round, 0.3f, { -2.6f, 1.3f, -5.0f });
        put(bare_ball, on_twin, round, 0.9f, { -1.3f, 1.3f, -5.0f });
        put(bare_ball, on_twin, { -0.6f, 0.6f, 0.6f }, 0.9f, { 0.0f, 1.3f, -5.0f }, true);
        put(bare_ball, material(wide), round, 0.0f, { 1.3f, 1.3f, -5.0f });
        put(ball, material(mask), round, 0.5f, { 2.6f, 1.3f, -5.0f });
        put(bare_ball, material(glossy), round, 0.2f, { -2.6f, 0.0f, -5.0f });
        put(bare_ball, material(lightmapped), round, 0.2f, { -1.3f, 0.0f, -5.0f });
        put(ball, material(plain), round, 0.2f, { 0.0f, 0.0f, -5.0f });
        put(points, on_leaf, round, 0.0f, { 1.3f, 0.0f, -5.0f });
        put(lines, on_leaf, round, 0.4f, { 2.6f, 0.0f, -5.0f });
        put(bare_ball, material(textured_glass), round, 0.0f, { -2.6f, -1.2f, -5.0f });
        put(bare_ball, material(blended({ 0.9f, 0.4f, 0.1f }, 0.6f, prep::BlendMode::Additive)), round, 0.0f,
            { -1.3f, -1.2f, -5.0f });
        put(bare_ball, material(blended({ 0.3f, 0.9f, 0.6f }, 0.7f, prep::BlendMode::Multiply)), round, 0.0f,
            { 0.0f, -1.2f, -5.0f });
        put(bare_ball, material(slab), round, 0.0f, { 1.3f, -1.2f, -5.0f });
        put(bare_ball, material(cut_glass), round, 0.4f, { 2.6f, -1.2f, -5.0f });
        // Glass over glass, crossing the row above it in depth.
        put(pane, material(blended({ 0.2f, 0.3f, 0.9f }, 0.35f, prep::BlendMode::Blend)), { 2.2f, 0.5f, 1.0f }, 0.35f,
            { 0.3f, -0.8f, -4.6f });
        put(pane, material(slab), { 0.7f, 0.9f, 1.0f }, -0.5f, { 0.9f, 0.4f, -3.9f });
        put(ball, material(satin), round, 0.2f, { -1.3f, 2.6f, -6.5f });
        put(ball, material(varnished), { 0.6f, 0.4f, 0.2f }, 0.2f, { 0.0f, 2.6f, -6.5f });
        put(ball, material(coated_glass), round, 0.2f, { 1.3f, 2.6f, -6.5f });
        put(ball, material(velvet), round, 0.2f, { 2.6f, 2.6f, -6.5f });
        put(ball, material(oily), round, 0.2f, { -2.6f, 2.6f, -6.5f });
        put(ball, material(brushed), round, 0.2f, { -3.9f, 2.6f, -6.5f });
        put(ball, material(chalk), round, 0.2f, { 3.9f, 2.6f, -6.5f });
        put(ball, on_leaf, round, 0.2f, { -3.9f, 1.3f, -6.5f });
        put(ball, material(prism), round, 0.2f, { -3.9f, 0.0f, -6.5f });
        put(ball, material(cup), round, 0.2f, { 3.9f, 1.3f, -6.5f });
        scene.transmission.max_blur = 0.5f;
        scene.brdf_table = prep::brdf_table(&pool);
        // The same for every scene, so prepared once.
        static const prep::Environment environment = render_test::environment_of(
            [](const render_test::Direction &d)
            {
                const double sky = d[1] > 0.0 ? 1.4 + d[1] : 0.25;
                const double sun = (d[0] * 0.48) + (d[1] * 0.8) + (d[2] * 0.36) > 0.98 ? 30.0 : 0.0;
                return render_test::Radiance{ sky + sun, (0.9 * sky) + sun, (0.8 * sky) + (0.7 * sun) };
            },
            pool
        );
        scene.environments.push_back(environment);
        return out;
    }

    // The scene under `look` from the origin along -Z, prepared the way frame::Runtime does it: views
    // draw glass opaque, and --no-cull keeps back faces except a volume's.
    inline frame::FrameDesc
    frame_of(const Scene &mixed, const frame::Look &look, uint32_t width, uint32_t height, uint32_t supersample = 1)
    {
        frame::FrameDesc f;
        f.look = look;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(YFOV, static_cast<float>(width) / static_cast<float>(height), ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.supersample = supersample;
        v.render_width = width * supersample;
        v.render_height = height * supersample;
        v.output_width = width;
        v.output_height = height;
        for (const Object &o : mixed.objects)
        {
            const prep::Material &m = mixed.prepared.materials[o.material];
            const scene::Topology topology = mixed.prepared.meshes[o.mesh].primitives[0].topology;
            frame::Draw draw;
            draw.mesh = o.mesh;
            draw.material = o.material;
            draw.first_instance = static_cast<uint32_t>(f.instances.size());
            draw.instance_count = 1;
            draw.flip_winding = o.mirrored;
            if (topology == scene::Topology::Triangles)
            {
                draw.draw_class = m.alpha_class == prep::AlphaClass::Blend  ? frame::DrawClass::Blend
                                  : m.alpha_class == prep::AlphaClass::Mask ? frame::DrawClass::Mask
                                                                            : frame::DrawClass::Opaque;
                if (draw.draw_class == frame::DrawClass::Blend && look.inspect != frame::Inspect::None)
                {
                    const bool masked =
                        m.blend_mode == prep::BlendMode::Transmission && m.coverage == prep::AlphaClass::Mask;
                    draw.draw_class = masked ? frame::DrawClass::Mask : frame::DrawClass::Opaque;
                }
                draw.cull_back = !m.double_sided && (look.back_faces == frame::BackFaces::Culled ||
                                                     prep::has_layer(m, prep::Layer::Volume));
            }
            else
            {
                draw.draw_class =
                    topology == scene::Topology::Points ? frame::DrawClass::Points : frame::DrawClass::Lines;
                draw.size = topology == scene::Topology::Points ? look.point_size : look.line_width;
            }
            draw.point_shape = look.point_shape;
            f.draws.push_back(draw);
            f.instances.push_back(o.transform);
            f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
        }

        prep::WorldBounds bounds;
        bounds.min = { -6.0, -2.0, -8.5 };
        bounds.max = { 6.0, 3.5, -3.0 };
        bounds.center = (bounds.min + bounds.max) * 0.5;
        bounds.radius = length(bounds.max - bounds.min) * 0.5;
        frame::Light sun;
        sun.type = frame::LightType::Directional;
        sun.direction = normalize(vec3{ -0.4f, -1.0f, -0.6f });
        sun.radiance = { 2.0f, 1.9f, 1.7f };
        sun.range = std::numeric_limits<float>::infinity();
        frame::Light lamp;
        lamp.type = frame::LightType::Spot;
        lamp.position = { 1.0f, 2.5f, -2.0f };
        lamp.direction = normalize(vec3{ -0.2f, -0.6f, -1.0f });
        lamp.radiance = { 6.0f, 3.0f, 9.0f };
        lamp.range = 20.0f;
        lamp.inner_cone = 0.3f;
        lamp.outer_cone = 0.7f;
        f.lights = { sun, lamp };
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
        if (look.shadows)
        {
            const frame::ShadowLight casting{ sun.type,
                                              {},
                                              normalize(dvec3{ static_cast<double>(sun.direction.x),
                                                               static_cast<double>(sun.direction.y),
                                                               static_cast<double>(sun.direction.z) }),
                                              0.0 };
            frame::ShadowMap map = frame::fit_shadow_map(casting, bounds);
            map.light = 0;
            f.lights[0].shadow_map = 0;
            f.shadow_maps.push_back(map);
        }
        f.ground.on = look.ground;
        f.ground.center = { 0.0f, -2.0f, -5.5f };
        f.ground.half_extent = static_cast<float>(4.0 * bounds.radius);
        f.scene_diameter = static_cast<float>(2.0 * bounds.radius);
        f.ao_radius = 0.3f;
        return f;
    }
} // namespace mixed_scene
