#pragma once

// The scenes, references and checks of the material layers, which run alike on both backends
// (test_cpu_material_layers.cpp and test_gpu_material_layers.cpp): a plane facing the eye in directional, ambient and
// image light, each pixel against the sum of the reference formulas in double.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/environments.h"
#include "tests/render/mixed_scene.h"
#include "tests/render/refraction_cases.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace material_layer_cases
{
    namespace ref = shared_math_cases::reference;
    using refraction_cases::D3;
    using refraction_cases::HEIGHT;
    using refraction_cases::Pixels;
    using refraction_cases::WIDTH;
    using render_test::add_layer;

    // A material at a point, its textures applied.
    struct Shown
    {
        D3 base_color = { 0.8, 0.5, 0.3 };
        double metallic = 0.0;
        double roughness = 0.5;
        double ior = 1.5;
        D3 f0 = { 0.04, 0.04, 0.04 };
        double specular_weight = 1.0;
        double transmission = 0.0;
        D3 n = { 0.0, 0.0, 1.0 };
    };

    // The plane's lights: directional ones by the unit direction toward them, an ambient one and an
    // environment of one radiance.
    struct Lights
    {
        struct Directional
        {
            D3 toward;
            D3 radiance;
        };
        std::vector<Directional> directional;
        double ambient = 0.0;
        double environment = 0.0;
    };

    // What a pixel sends to the eye, and the share of the background it lets through.
    struct Sent
    {
        D3 color{};
        D3 background{};
    };

    inline D3 unit(const D3 &a)
    {
        const double inverse = 1.0 / std::sqrt(ref::dot(a, a));
        return { a[0] * inverse, a[1] * inverse, a[2] * inverse };
    }

    inline double cosine(const D3 &a, const D3 &b)
    {
        return ref::clamp01(ref::dot(a, b));
    }

    inline Sent sent(const Shown &m, const Lights &lights, const D3 &v, const prep::PreparedImage &table)
    {
        const double n_dot_v = std::clamp(ref::dot(m.n, v), 1e-4, 1.0);
        const double roughness = std::max(m.roughness, 0.03);
        const std::array<double, 2> split = render_test::table_at(table, n_dot_v, roughness);
        Sent out;
        for (const Lights::Directional &light : lights.directional)
        {
            const D3 &l = light.toward;
            const D3 h = unit({ l[0] + v[0], l[1] + v[1], l[2] + v[2] });
            const D3 reflected =
                ref::brdf_direct({ m.base_color[0], m.base_color[1], m.base_color[2], m.metallic, m.roughness, m.f0[0],
                                   m.f0[1], m.f0[2], m.specular_weight, cosine(m.n, l), n_dot_v, cosine(m.n, h),
                                   cosine(v, h), 1.0 - m.transmission });
            const D3 through = ref::transmission_btdf({ m.base_color[0],
                                                        m.base_color[1],
                                                        m.base_color[2],
                                                        m.transmission,
                                                        m.metallic,
                                                        m.roughness,
                                                        m.ior,
                                                        m.f0[0],
                                                        m.f0[1],
                                                        m.f0[2],
                                                        m.specular_weight,
                                                        m.n[0],
                                                        m.n[1],
                                                        m.n[2],
                                                        v[0],
                                                        v[1],
                                                        v[2],
                                                        l[0],
                                                        l[1],
                                                        l[2] });
            for (size_t c = 0; c < 3; ++c)
            {
                out.color.at(c) += (reflected.at(c) + through.at(c)) * light.radiance.at(c);
            }
        }
        const double e = lights.environment;
        const D3 image = ref::ibl_radiance({ m.base_color[0], m.base_color[1], m.base_color[2], m.metallic, roughness,
                                             m.f0[0], m.f0[1], m.f0[2], m.specular_weight, n_dot_v, split[0], split[1],
                                             e, e, e, ref::PI * e, ref::PI * e, ref::PI * e, 1.0 - m.transmission });
        const double remainder =
            ref::dielectric_remainder(m.f0, m.specular_weight, roughness, n_dot_v, split[0], split[1]);
        for (size_t c = 0; c < 3; ++c)
        {
            const double diffuse = m.base_color.at(c) * (1.0 - m.metallic);
            out.color.at(c) += (lights.ambient * diffuse * (1.0 - m.transmission)) + image.at(c);
            out.background.at(c) = diffuse * m.transmission * remainder;
        }
        return out;
    }

    // `m` as the core slots hold it.
    inline prep::Material material_of(const Shown &m)
    {
        prep::Material out = refraction_cases::dielectric(m.base_color, m.roughness);
        out.metallic = static_cast<float>(m.metallic);
        out.ior = static_cast<float>(m.ior);
        return out;
    }

    // One material of a scene, and what it should show.
    struct Case
    {
        std::string name;
        prep::Material material;
        Shown shown;
    };

    // Light from the front, off the mirror direction and near it.
    inline Lights front_lights()
    {
        return { { { unit({ -0.4, 0.5, 1.0 }), { 0.5, 0.4, 0.3 } }, { unit({ 0.1, -0.1, 1.0 }), { 0.2, 0.2, 0.3 } } },
                 0.1,
                 0.25 };
    }

    // Renders a plane of each case over a black and a gray background and checks a grid of pixels.
    inline void expect_cases(
        render::Backend &backend,
        prep::PreparedScene scene,
        const std::vector<Case> &cases,
        const Lights &lights,
        const frame::Look &look = {}
    )
    {
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        scene.brdf_table = table;
        scene.environments = { render_test::uniform_environment(static_cast<float>(lights.environment), pool) };
        for (const Case &c : cases)
        {
            scene.materials.push_back(c.material);
        }
        if (scene.meshes.empty())
        {
            scene.meshes = { refraction_cases::square(-2.0) };
        }
        refraction_cases::upload(backend, scene);
        for (uint32_t i = 0; i < cases.size(); ++i)
        {
            for (const double background : { 0.0, 0.6 })
            {
                frame::FrameDesc f = refraction_cases::frame_of({ background, background, background });
                f.look.textures = look.textures;
                refraction_cases::add_draw(f, 0, i, refraction_cases::class_of(cases[i].material));
                for (const Lights::Directional &light : lights.directional)
                {
                    frame::Light l;
                    l.type = frame::LightType::Directional;
                    l.direction = { static_cast<float>(-light.toward[0]), static_cast<float>(-light.toward[1]),
                                    static_cast<float>(-light.toward[2]) };
                    l.radiance = { static_cast<float>(light.radiance[0]), static_cast<float>(light.radiance[1]),
                                   static_cast<float>(light.radiance[2]) };
                    l.range = std::numeric_limits<float>::infinity();
                    f.lights.push_back(l);
                }
                frame::Light ambient;
                ambient.type = frame::LightType::Ambient;
                const auto level = static_cast<float>(lights.ambient);
                ambient.radiance = { level, level, level };
                f.lights.push_back(ambient);
                const Pixels image = refraction_cases::pixels_of(backend.render(f));
                const refraction_cases::Eye eye = refraction_cases::perspective_eye(1);
                for (uint32_t y = 1; y < HEIGHT; y += 5)
                {
                    for (uint32_t x = 1; x < WIDTH; x += 5)
                    {
                        const D3 r = unit(eye.ray(x + 0.5, y + 0.5)[1]);
                        const Sent s = sent(cases[i].shown, lights, { -r[0], -r[1], -r[2] }, *table);
                        D3 want{};
                        for (size_t c = 0; c < 3; ++c)
                        {
                            want.at(c) = s.color.at(c) + (s.background.at(c) * ref::srgb_decode(background));
                        }
                        refraction_cases::expect_codes(
                            image.at(x, y), want, 1,
                            cases[i].name + " at " + std::to_string(x) + "," + std::to_string(y)
                        );
                    }
                }
            }
        }
    }

    inline prep::Material with_specular(
        prep::Material m,
        const D3 &f0,
        double weight,
        prep::PreparedScene &scene,
        prep::TextureSlot color = {},
        prep::TextureSlot weights = {}
    )
    {
        add_layer(
            m, prep::Layer::Specular,
            prep::SpecularParams{
                .color_texture = color,
                .weight_texture = weights,
                .f0 = { static_cast<float>(f0[0]), static_cast<float>(f0[1]), static_cast<float>(f0[2]) },
                .weight = static_cast<float>(weight) },
            scene
        );
        return m;
    }

    // KHR_materials_specular: a colored F0 and a weight on dielectrics, F0 above 1 clamped, nothing on
    // metals, half of it on a half-metal, and ior 0, whose F0 is the color.
    inline void specular(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, const Shown &core, const D3 &f0, double weight)
        {
            Case c{ name, with_specular(material_of(core), f0, weight, scene), core };
            c.shown.f0 = { std::min(f0[0], 1.0), std::min(f0[1], 1.0), std::min(f0[2], 1.0) };
            c.shown.specular_weight = weight;
            cases.push_back(std::move(c));
        };
        add("colored", {}, { 0.04, 0.02, 0.01 }, 1.0);
        add("half weight", {}, { 0.04, 0.02, 0.01 }, 0.5);
        add("no weight", {}, { 0.04, 0.04, 0.04 }, 0.0);
        add("above 1", { .roughness = 0.2 }, { 3.0, 0.5, 0.0 }, 0.75);
        add("metal", { .metallic = 1.0 }, { 0.5, 0.0, 0.2 }, 0.25);
        add("half metal", { .metallic = 0.5 }, { 0.5, 0.0, 0.2 }, 0.25);
        add("ior 0", { .ior = 0.0 }, { 1.0, 0.5, 0.2 }, 0.5);
        expect_cases(backend, std::move(scene), cases, front_lights());
    }

    // The color comes from an sRGB image and the weight from its alpha, for which preparation asks no
    // linear view. Without textures the factors stay.
    inline void specular_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const uint32_t texture = mixed_scene::add_texture(
            scene,
            mixed_scene::image_of(
                1, 1, prep::TexelFormat::RGBA8, true, [](double, double) { return std::array{ 0.8, 0.6, 0.2, 0.4 }; }
            )
        );
        const D3 f0 = { 0.5, 0.4, 0.3 };
        const Shown core;
        const prep::Material m = with_specular(
            material_of(core), f0, 0.75, scene, mixed_scene::slot(texture), mixed_scene::slot(texture, prep::Channel::A)
        );
        Shown textured = core;
        textured.f0 = { f0[0] * ref::srgb_decode(0.8), f0[1] * ref::srgb_decode(0.6), f0[2] * ref::srgb_decode(0.2) };
        textured.specular_weight = 0.75 * 0.4;
        const prep::Material scaled =
            with_specular(material_of(core), f0, 0.75, scene, {}, mixed_scene::slot(texture, prep::Channel::A));
        Shown weighted = core;
        weighted.f0 = f0;
        weighted.specular_weight = 0.75 * 0.4;
        expect_cases(
            backend, scene, { { "specular textures", m, textured }, { "weight texture alone", scaled, weighted } },
            front_lights()
        );
        Shown plain = core;
        plain.f0 = f0;
        plain.specular_weight = 0.75;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", m, plain } }, front_lights(), look);
    }

    // The strongest channel of F0, times the weight, takes from the light that comes through from behind
    // and from the background. Without weight all of it comes through, also at ior 0.
    inline void specular_over_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, double ior, const D3 &f0, double weight)
        {
            Shown shown;
            shown.ior = ior;
            shown.roughness = 0.4;
            shown.f0 = f0;
            shown.specular_weight = weight;
            shown.transmission = 0.8;
            prep::Material m = with_specular(material_of(shown), f0, weight, scene);
            m = render_test::transmissive(m, 0.8f, prep::AlphaClass::Opaque, scene);
            cases.push_back({ name, m, shown });
        };
        add("colored glass", 1.5, { 0.6, 0.3, 0.1 }, 0.5);
        add("glass without specular", 1.5, { 0.04, 0.04, 0.04 }, 0.0);
        add("ior 0 without specular", 0.0, { 1.0, 1.0, 1.0 }, 0.0);
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.3, 0.4, 0.5 } });
        expect_cases(backend, std::move(scene), cases, lights);
    }

    // The Unlit style shades transmission alone, whose block it still finds behind the specular layer's.
    inline void transmission_block_after_specular(render::Backend &backend)
    {
        prep::PreparedScene scene;
        scene.meshes = { refraction_cases::square(-2.0) };
        prep::Material m =
            with_specular(refraction_cases::dielectric({ 0.25, 0.5, 0.75 }), { 0.9, 0.8, 0.7 }, 0.9, scene);
        scene.materials = { render_test::transmissive(m, 0.5f, prep::AlphaClass::Opaque, scene) };
        refraction_cases::upload(backend, scene);
        frame::FrameDesc f = refraction_cases::frame_of({ 1.0, 1.0, 1.0 });
        f.look.style = frame::Style::Unlit;
        refraction_cases::add_draw(f, 0, 0, frame::DrawClass::Blend);
        // Half of the color, and half of the white background tinted by it.
        refraction_cases::expect_codes(
            refraction_cases::pixels_of(backend.render(f)).at(WIDTH / 2, HEIGHT / 2), { 0.25, 0.5, 0.75 }, 1,
            "transmission behind another block"
        );
    }
} // namespace material_layer_cases
