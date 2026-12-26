#pragma once

// The scenes, references and checks of the material layers, which run alike on both backends
// (test_cpu_material_layers.cpp and test_gpu_material_layers.cpp): a plane facing the eye in directional, ambient and
// image light, each pixel against the sum of the reference formulas in double.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/scene/scene.h"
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
#include <optional>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace material_layer_cases
{
    namespace ref = shared_math_cases::reference;
    using ref::PI;
    using refraction_cases::D3;
    using refraction_cases::HEIGHT;
    using refraction_cases::Pixels;
    using refraction_cases::WIDTH;
    using render_test::add_layer;

    // The clearcoat of a material at a point, its textures applied.
    struct Coat
    {
        double factor = 0.0;
        double roughness = 0.0;
        double f0 = 0.04;
        D3 color = { 1.0, 1.0, 1.0 };
        D3 n = { 0.0, 0.0, 1.0 };
    };

    // The thin film of a material at a point, its textures applied.
    struct Film
    {
        double factor = 0.0;
        double ior = 1.3;
        double thickness = 0.0; // nanometers
    };

    // The anisotropy of a material at a point, its textures applied.
    struct Brush
    {
        double strength = 0.0;
        double rule = 0.0;           // a scene::AnisotropyRule
        D3 axis = { 1.0, 0.0, 0.0 }; // in world space, before a normal map tilts the surface
    };

    // The diffuse transmission of a material at a point, its textures applied.
    struct Through
    {
        double factor = 0.0;
        D3 color = { 1.0, 1.0, 1.0 };
        D3 attenuation = { 1.0, 1.0, 1.0 }; // of the volume behind the surface
    };

    // The sheen of a material at a point, its textures applied.
    struct Sheen
    {
        D3 color{};
        double roughness = 0.0;
    };

    // A material at a point, its textures applied.
    struct Shown
    {
        D3 base_color = { 0.8, 0.5, 0.3 };
        double metallic = 0.0;
        double roughness = 0.5;
        double diffuse_roughness = 0.0;
        double ior = 1.5;
        D3 emissive{};
        double occlusion = 1.0;
        D3 f0 = { 0.04, 0.04, 0.04 };
        double specular_weight = 1.0;
        double transmission = 0.0;
        D3 n = { 0.0, 0.0, 1.0 };
        Film film; // over f0, specular_weight and the metal's base color
        Brush brush;
        Through through;
        Sheen sheen;
        Coat coat;
        D3 lightmap = { 1.0, 1.0, 1.0 };
    };

    enum class Shadow : uint8_t
    {
        None,    // the light has no map
        Mapped,  // and nothing between it and the plane
        Blocked, // by a square behind the eye
    };

    // What each direction adds to a sloped environment's radiance of 1, times its cosine with this.
    constexpr D3 SLOPE = { 0.5, 0.2, -0.6 };

    // The plane's lights: directional ones by the unit direction toward them, an ambient one and an
    // environment of one radiance or a sloped one, turned about the vertical axis by `turn`. The image light's
    // reference reads a specular reflection from an environment of one radiance only, so a sloped one needs a
    // material without any.
    struct Lights
    {
        struct Directional
        {
            D3 toward;
            D3 radiance;
            Shadow shadow = Shadow::None;
        };
        std::vector<Directional> directional;
        double ambient = 0.0;
        double environment = 0.0;
        bool sloped = false;
        double turn = 0.0;

        // SLOPE in the world, zero for one radiance.
        [[nodiscard]] D3 slope() const
        {
            const double c = std::cos(turn);
            const double s = std::sin(turn);
            return sloped ? D3{ (c * SLOPE[0]) + (s * SLOPE[2]), SLOPE[1], (c * SLOPE[2]) - (s * SLOPE[0]) } : D3{};
        }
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

    // The base's specular lobe, round or stretched.
    struct Lobe
    {
        double roughness = 0.0;
        bool stretched = false;
        ref::Stretch stretch;

        explicit Lobe(const Shown &m) : roughness(m.roughness), stretched(m.brush.strength > 0.0)
        {
            if (stretched)
            {
                const double off = ref::dot(m.brush.axis, m.n);
                stretch = ref::stretch_of(m.roughness, m.brush.strength, m.brush.rule);
                stretch.tangent = unit({ m.brush.axis[0] - (off * m.n[0]), m.brush.axis[1] - (off * m.n[1]),
                                         m.brush.axis[2] - (off * m.n[2]) });
                stretch.bitangent = ref::cross(m.n, stretch.tangent);
            }
        }

        [[nodiscard]] double along(const D3 &n, const D3 &v, const D3 &l, const D3 &h) const
        {
            return stretched ? ref::stretched_lobe(stretch, n, v, l)
                             : ref::specular_lobe(
                                   roughness, cosine(n, l), std::clamp(ref::dot(n, v), 1e-4, 1.0), cosine(n, h)
                               );
        }

        // Where image light reads the BRDF table.
        [[nodiscard]] double image_roughness() const
        {
            return stretched ? ref::stretched_roughness(stretch) : std::max(roughness, 0.03);
        }
    };

    // The light a diffuse surface sends to the eye at `v` from the environment.
    inline D3 diffuse_image(const Shown &m, const Lights &lights, const D3 &v, double n_dot_v)
    {
        const double e = lights.environment;
        const D3 slope = lights.slope();
        // The radiance's spherical harmonics, one color.
        std::array<double, render::cpu::checks::SHARED_INPUTS> sh{};
        for (size_t c = 0; c < 3; ++c)
        {
            sh.at(c) = e / 0.282095;
            sh.at(3 + c) = e * slope[1] / 0.488603;
            sh.at(6 + c) = e * slope[2] / 0.488603;
            sh.at(9 + c) = e * slope[0] / 0.488603;
        }
        const double irradiance = PI * e * (1.0 + (2.0 / 3.0 * ref::dot(slope, m.n)));
        return ref::rough_radiance(
            m.base_color, m.diffuse_roughness, n_dot_v, { irradiance, irradiance, irradiance },
            ref::rough_sh_irradiance(sh, m.n, v)
        );
    }

    // Of a surface facing +Z.
    inline Sent sent(Shown m, const Lights &lights, const D3 &v, const prep::PreparedImage &table)
    {
        const double n_dot_v = std::clamp(ref::dot(m.n, v), 1e-4, 1.0);
        const auto [factor, film_ior, thickness] = m.film;
        const D3 metal_f0 = ref::film_f0(film_ior, thickness, m.roughness, n_dot_v, factor, m.base_color);
        m.f0 = ref::film_dielectric_f0(film_ior, thickness, m.roughness, n_dot_v, factor, m.f0, m.specular_weight);
        m.specular_weight = std::lerp(m.specular_weight, 1.0, factor);
        const Lobe lobe(m);
        const double left = (1.0 - m.transmission) * (1.0 - m.through.factor); // of the diffuse lobe
        const double roughness = lobe.image_roughness();
        const std::array<double, 2> split = render_test::table_at(table, n_dot_v, roughness);
        const double coat_n_dot_v = std::clamp(ref::dot(m.coat.n, v), 1e-4, 1.0);
        Sent out;
        out.color = m.emissive;
        const double e = lights.environment;
        D3 coat = { e * m.occlusion, e * m.occlusion, e * m.occlusion };
        D3 sheen{};
        // The light on the far side, as an even radiance.
        const double rear = e * (1.0 - (2.0 / 3.0 * ref::dot(lights.slope(), m.n))) * m.occlusion;
        D3 behind = { rear, rear, rear };
        for (const Lights::Directional &light : lights.directional)
        {
            const D3 &l = light.toward;
            const D3 h = unit({ l[0] + v[0], l[1] + v[1], l[2] + v[2] });
            const D3 color =
                ref::rough_color(m.base_color, m.diffuse_roughness, cosine(m.n, l), n_dot_v, ref::dot(l, v));
            const D3 reflected =
                ref::brdf_of_lobe({ color[0], color[1], color[2], metal_f0[0], metal_f0[1], metal_f0[2], m.metallic,
                                    m.f0[0], m.f0[1], m.f0[2], m.specular_weight, lobe.along(m.n, v, l, h),
                                    cosine(m.n, l), cosine(v, h), left });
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
            const double brushed = ref::sheen_direct(m.sheen.roughness, n_dot_v, cosine(m.n, l), cosine(m.n, h));
            const double coated =
                ref::coat_direct(m.coat.roughness, cosine(m.coat.n, l), coat_n_dot_v, cosine(m.coat.n, h));
            // A surface facing away from a light is in its own shadow.
            const double front =
                light.shadow == Shadow::None || (light.shadow == Shadow::Mapped && l[2] > 0.0) ? 1.0 : 0.0;
            const double either = light.shadow == Shadow::Blocked ? 0.0 : 1.0;
            for (size_t c = 0; c < 3; ++c)
            {
                const double radiance = light.radiance.at(c);
                out.color.at(c) += ((reflected.at(c) * front) + (through.at(c) * either)) * radiance;
                behind.at(c) += std::max(-ref::dot(m.n, l), 0.0) / PI * either * radiance;
                sheen.at(c) += brushed * front * radiance;
                coat.at(c) += coated * front * radiance;
            }
        }
        const D3 diffuse_light = diffuse_image(m, lights, v, n_dot_v);
        const D3 image = ref::ibl_of_metal_f0(
            { diffuse_light[0], diffuse_light[1], diffuse_light[2], metal_f0[0], metal_f0[1], metal_f0[2],
              m.metallic,       roughness,        m.f0[0],          m.f0[1],     m.f0[2],     m.specular_weight,
              n_dot_v,          split[0],         split[1],         e,           e,           e,
              ref::PI * e,      ref::PI * e,      ref::PI * e,      left }
        );
        const D3 even = ref::rough_even(m.base_color, m.diffuse_roughness, n_dot_v);
        const double remainder =
            ref::dielectric_remainder(m.f0, m.specular_weight, roughness, n_dot_v, split[0], split[1]);
        const double albedo = ref::sheen_albedo(m.sheen.roughness, n_dot_v);
        const double under = ref::sheen_transmittance(m.sheen.color, albedo);
        const double weight = ref::coat_weight(m.coat.factor, m.coat.f0, coat_n_dot_v);
        const D3 transmittance = ref::coat_transmittance(m.coat.color, m.coat.factor, weight);
        for (size_t c = 0; c < 3; ++c)
        {
            const double diffuse = m.base_color.at(c) * (1.0 - m.metallic);
            const double through = m.through.color.at(c) * m.through.attenuation.at(c) * m.through.factor *
                                   (1.0 - m.transmission) * (1.0 - m.metallic);
            const double ambient = lights.ambient * ((even.at(c) * (1.0 - m.metallic) * left) + through);
            out.color.at(c) += ((ambient + image.at(c)) * m.occlusion) + (behind.at(c) * through * remainder);
            sheen.at(c) += (lights.ambient + e) * m.occlusion * albedo;
            out.color.at(c) = (out.color.at(c) * under) + (sheen.at(c) * m.sheen.color.at(c));
            out.color.at(c) = ((out.color.at(c) * transmittance.at(c)) + (coat.at(c) * weight)) * m.lightmap.at(c);
            out.background.at(c) = diffuse * m.transmission * remainder * m.occlusion * under * transmittance.at(c);
        }
        return out;
    }

    // `m` as the core slots hold it, without its normal and occlusion.
    inline prep::Material material_of(const Shown &m)
    {
        prep::Material out = refraction_cases::dielectric(m.base_color, m.roughness);
        out.metallic = static_cast<float>(m.metallic);
        out.ior = static_cast<float>(m.ior);
        out.emissive = { static_cast<float>(m.emissive[0]), static_cast<float>(m.emissive[1]),
                         static_cast<float>(m.emissive[2]) };
        return out;
    }

    // One material of a scene, and what it should show.
    struct Case
    {
        std::string name;
        prep::Material material;
        Shown shown;
    };

    // The plane the cases show: 20 units wide around (0, 0, -2) with the world axes for its own, which
    // `rows` turn or mirror.
    struct Plane
    {
        std::array<D3, 3> rows = { D3{ 1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, 1.0 } };
        bool mirrored = false;
        bool tangents = true;
        D3 vertex_normal = { 0.0, 0.0, 1.0 };

        // The world normal of a mesh normal, turned to the eye's side as the plane is.
        [[nodiscard]] D3 normal(const D3 &n) const
        {
            const double side = rows[2][2] < 0.0 ? -1.0 : 1.0;
            return { side * ref::dot(rows[0], n), side * ref::dot(rows[1], n), side * ref::dot(rows[2], n) };
        }

        // The world direction `rotation` radians on from the tangents, as a mesh normal's bitangent counts it.
        [[nodiscard]] D3 direction(double rotation) const
        {
            const D3 b = unit(ref::cross(vertex_normal, { 1.0, 0.0, 0.0 }));
            const D3 d = { std::cos(rotation) + (std::sin(rotation) * b[0]), std::sin(rotation) * b[1],
                           std::sin(rotation) * b[2] };
            return { ref::dot(rows[0], d), ref::dot(rows[1], d), ref::dot(rows[2], d) };
        }

        [[nodiscard]] prep::PreparedMesh mesh() const
        {
            prep::PreparedMesh out = refraction_cases::square(0.0);
            prep::PreparedPrimitive &p = out.primitives[0];
            p.normals.assign(
                4, { static_cast<float>(vertex_normal[0]), static_cast<float>(vertex_normal[1]),
                     static_cast<float>(vertex_normal[2]) }
            );
            p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
            if (tangents)
            {
                p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
            }
            return out;
        }

        [[nodiscard]] frame::InstanceTransform transform() const
        {
            frame::InstanceTransform t;
            for (size_t r = 0; r < 3; ++r)
            {
                t.rows.at(r) = { static_cast<float>(rows.at(r)[0]), static_cast<float>(rows.at(r)[1]),
                                 static_cast<float>(rows.at(r)[2]), r == 2 ? -2.0f : 0.0f };
            }
            return t;
        }
    };

    inline void add_lights(frame::FrameDesc &f, const Lights &lights)
    {
        prep::WorldBounds bounds;
        bounds.min = { -10.0, -10.0, -2.0 };
        bounds.max = { 10.0, 10.0, 1.0 };
        bounds.center = (bounds.min + bounds.max) * 0.5;
        bounds.radius = length(bounds.max - bounds.min) * 0.5;
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
        for (const Lights::Directional &light : lights.directional)
        {
            frame::Light l;
            l.type = frame::LightType::Directional;
            l.direction = { static_cast<float>(-light.toward[0]), static_cast<float>(-light.toward[1]),
                            static_cast<float>(-light.toward[2]) };
            l.radiance = { static_cast<float>(light.radiance[0]), static_cast<float>(light.radiance[1]),
                           static_cast<float>(light.radiance[2]) };
            l.range = std::numeric_limits<float>::infinity();
            if (light.shadow != Shadow::None)
            {
                frame::ShadowMap map = frame::fit_shadow_map(
                    { l.type, {}, dvec3{ -light.toward[0], -light.toward[1], -light.toward[2] }, 0.0 }, bounds
                );
                map.light = static_cast<uint32_t>(f.lights.size());
                l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
                f.shadow_maps.push_back(map);
            }
            f.lights.push_back(l);
        }
        frame::Light ambient;
        ambient.type = frame::LightType::Ambient;
        const auto level = static_cast<float>(lights.ambient);
        ambient.radiance = { level, level, level };
        f.lights.push_back(ambient);
    }

    // Light from the front, off the mirror direction and near it.
    inline Lights front_lights()
    {
        return { { { unit({ -0.4, 0.5, 1.0 }), { 0.5, 0.4, 0.3 } }, { unit({ 0.1, -0.1, 1.0 }), { 0.2, 0.2, 0.3 } } },
                 0.1,
                 0.25 };
    }

    inline prep::Environment sloped_environment(float radiance, platform::ThreadPool &pool)
    {
        static const prep::Environment sloped = render_test::environment_of(
            [](const render_test::Direction &d)
            {
                const double l = 1.0 + ref::dot(SLOPE, d);
                return render_test::Radiance{ l, l, l };
            },
            pool
        );
        prep::Environment out = sloped;
        out.intensity = radiance;
        return out;
    }

    // Renders the plane in each case's material over a black and a gray background and checks a grid of
    // pixels.
    inline void expect_cases(
        render::Backend &backend,
        prep::PreparedScene scene,
        const std::vector<Case> &cases,
        const Lights &lights,
        const Plane &plane = {},
        const frame::Look &look = {}
    )
    {
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        scene.brdf_table = table;
        // Without one, the BRDF table still serves transmission.
        if (lights.environment > 0.0)
        {
            scene.environments = {
                lights.sloped ? sloped_environment(static_cast<float>(lights.environment), pool)
                              : render_test::uniform_environment(static_cast<float>(lights.environment), pool)
            };
        }
        for (const Case &c : cases)
        {
            scene.materials.push_back(c.material);
        }
        scene.meshes = { plane.mesh(), refraction_cases::square(1.0) };
        refraction_cases::upload(backend, scene);
        const bool blocked = std::ranges::any_of(
            lights.directional, [](const Lights::Directional &l) { return l.shadow == Shadow::Blocked; }
        );
        const refraction_cases::Eye eye = refraction_cases::perspective_eye(1);
        for (uint32_t i = 0; i < cases.size(); ++i)
        {
            for (const double background : { 0.0, 0.6 })
            {
                frame::FrameDesc f = refraction_cases::frame_of({ background, background, background });
                f.look.textures = look.textures;
                f.look.flat_shading = look.flat_shading;
                refraction_cases::add_draw(f, 0, i, refraction_cases::class_of(cases[i].material));
                f.instances[0] = plane.transform();
                f.draws[0].flip_winding = plane.mirrored;
                if (blocked)
                {
                    refraction_cases::add_draw(f, 1, i, frame::DrawClass::Opaque);
                }
                add_lights(f, lights);
                f.environment_rotation = to_mat4(to_dmat4(from_axis_angle({ 0.0, 1.0, 0.0 }, lights.turn)));
                const Pixels image = refraction_cases::pixels_of(backend.render(f));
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

    // A texture of one texel, linear or sRGB, its channels rounded to codes.
    inline uint32_t add_texel(prep::PreparedScene &scene, const std::array<double, 4> &texel, bool srgb)
    {
        return mixed_scene::add_texture(
            scene,
            mixed_scene::image_of(1, 1, prep::TexelFormat::RGBA8, srgb, [&texel](double, double) { return texel; })
        );
    }

    // A normal map that tilts the whole surface, and the mesh normal it gives under `scale`.
    struct NormalMap
    {
        prep::TextureSlot slot;
        D3 normal{};
    };

    inline NormalMap normal_map(prep::PreparedScene &scene, const D3 &tilt, double scale = 1.0)
    {
        const D3 n = unit(tilt);
        const std::array<double, 4> texel = { 0.5 + (0.5 * n[0]), 0.5 + (0.5 * n[1]), 0.5 + (0.5 * n[2]), 1.0 };
        const auto read = [&texel](size_t c)
        { return (2.0 * static_cast<double>(std::lround(texel.at(c) * 255.0)) / 255.0) - 1.0; };
        NormalMap out;
        out.slot = mixed_scene::slot(add_texel(scene, texel, false));
        out.slot.scale = static_cast<float>(scale);
        out.normal = unit({ read(0) * scale, read(1) * scale, read(2) });
        return out;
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
        expect_cases(backend, scene, { { "no textures", m, plain } }, front_lights(), {}, look);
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

    // `m` under a film of `film`'s values, before its textures. Its thickness goes from `thinnest` to the
    // film's where a texture says which.
    inline prep::Material with_film(
        prep::Material m,
        const Film &film,
        prep::PreparedScene &scene,
        prep::TextureSlot factor = {},
        prep::TextureSlot thickness = {},
        double thinnest = 0.0
    )
    {
        add_layer(
            m, prep::Layer::Iridescence,
            prep::IridescenceParams{ .factor_texture = factor,
                                     .thickness_texture = thickness,
                                     .factor = static_cast<float>(film.factor),
                                     .ior = static_cast<float>(film.ior),
                                     .thickness_min = static_cast<float>(thinnest),
                                     .thickness_max = static_cast<float>(film.thickness) },
            scene
        );
        return m;
    }

    // `directed` where the texture holds a direction too.
    inline prep::Material with_anisotropy(
        prep::Material m,
        const Brush &brush,
        double rotation,
        prep::PreparedScene &scene,
        prep::TextureSlot texture = {},
        bool directed = false
    )
    {
        add_layer(
            m, prep::Layer::Anisotropy,
            prep::AnisotropyParams{ .texture = texture,
                                    .strength = static_cast<float>(brush.strength),
                                    .cosine = static_cast<float>(std::cos(rotation)),
                                    .sine = static_cast<float>(std::sin(rotation)),
                                    .rule = static_cast<uint32_t>(brush.rule),
                                    .directed = directed ? 1U : 0U },
            scene
        );
        return m;
    }

    inline prep::Material with_diffuse_roughness(
        prep::Material m, double roughness, prep::PreparedScene &scene, prep::TextureSlot texture = {}
    )
    {
        add_layer(
            m, prep::Layer::DiffuseRoughness,
            prep::DiffuseRoughnessParams{ .texture = texture, .roughness = static_cast<float>(roughness) }, scene
        );
        return m;
    }

    // `m` with `through`'s factor and color, before their textures.
    inline prep::Material with_diffuse_transmission(
        prep::Material m,
        const Through &through,
        prep::PreparedScene &scene,
        prep::TextureSlot color = {},
        prep::TextureSlot factor = {}
    )
    {
        const D3 &c = through.color;
        add_layer(
            m, prep::Layer::DiffuseTransmission,
            prep::DiffuseTransmissionParams{
                .color_texture = color,
                .factor_texture = factor,
                .color = { static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]) },
                .factor = static_cast<float>(through.factor) },
            scene
        );
        return m;
    }

    struct CoatMaps
    {
        prep::TextureSlot factor;
        prep::TextureSlot roughness;
        prep::TextureSlot normal;
    };

    // `m` under a coat of `coat`'s values, before its textures.
    inline prep::Material
    with_clearcoat(prep::Material m, const Coat &coat, prep::PreparedScene &scene, const CoatMaps &maps = {})
    {
        add_layer(
            m, prep::Layer::Clearcoat,
            prep::ClearcoatParams{ .factor_texture = maps.factor,
                                   .roughness_texture = maps.roughness,
                                   .normal_texture = maps.normal,
                                   .factor = static_cast<float>(coat.factor),
                                   .roughness = static_cast<float>(coat.roughness),
                                   .f0 = static_cast<float>(coat.f0),
                                   .color = { static_cast<float>(coat.color[0]), static_cast<float>(coat.color[1]),
                                              static_cast<float>(coat.color[2]) } },
            scene
        );
        return m;
    }

    // `m` under a sheen of `sheen`'s values, before its textures.
    inline prep::Material with_sheen(
        prep::Material m,
        const Sheen &sheen,
        prep::PreparedScene &scene,
        prep::TextureSlot color = {},
        prep::TextureSlot roughness = {}
    )
    {
        add_layer(
            m, prep::Layer::Sheen,
            prep::SheenParams{ .color_texture = color,
                               .roughness_texture = roughness,
                               .color = { static_cast<float>(sheen.color[0]), static_cast<float>(sheen.color[1]),
                                          static_cast<float>(sheen.color[2]) },
                               .roughness = static_cast<float>(sheen.roughness) },
            scene
        );
        return m;
    }

    // KHR_materials_iridescence on dielectric, metal and what lies between, under a part of a film, over the
    // specular layer, whose weight counts for the base under the film, and under sheen and coat.
    inline void iridescence(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, Shown shown, const Film &film)
        {
            shown.film = film;
            cases.push_back({ name, with_film(material_of(shown), film, scene), shown });
        };
        const Film whole = { .factor = 1.0, .thickness = 400.0 };
        add("film on dielectric", {}, whole);
        add("film on metal", { .metallic = 1.0 }, whole);
        add("film on half metal", { .metallic = 0.5 }, { .factor = 1.0, .ior = 1.8, .thickness = 300.0 });
        add("half film", { .metallic = 0.3 }, { .factor = 0.5, .ior = 2.0, .thickness = 250.0 });
        add("film on a mirror", { .metallic = 1.0, .roughness = 0.0 }, whole);
        add("film on the roughest", { .roughness = 1.0 }, { .factor = 1.0, .ior = 2.0, .thickness = 500.0 });
        add("thick film", { .metallic = 1.0 }, { .factor = 1.0, .ior = 1.6, .thickness = 1e6 });
        for (const double weight : { 0.0, 0.5 })
        {
            Shown shown;
            shown.f0 = { 0.4, 0.2, 0.1 };
            shown.specular_weight = weight;
            shown.film = { .factor = 0.75, .ior = 1.5, .thickness = 350.0 };
            const prep::Material below = with_specular(material_of(shown), shown.f0, weight, scene);
            cases.push_back({ "film over the specular layer", with_film(below, shown.film, scene), shown });
        }
        Shown all;
        all.metallic = 0.5;
        all.film = whole;
        all.sheen = { { 0.2, 0.7, 0.5 }, 0.5 };
        all.coat = { .factor = 0.8, .roughness = 0.4 };
        const prep::Material below = with_film(material_of(all), all.film, scene);
        cases.push_back({ "film under sheen and coat",
                          with_clearcoat(with_sheen(below, all.sheen, scene), all.coat, scene), all });
        expect_cases(backend, std::move(scene), cases, front_lights());
    }

    // The film takes from the light that comes through from behind and from the background what it reflects.
    inline void iridescence_over_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        Shown shown;
        shown.roughness = 0.3;
        shown.transmission = 0.8;
        shown.film = { .factor = 1.0, .ior = 2.0, .thickness = 300.0 };
        const prep::Material film = with_film(material_of(shown), shown.film, scene);
        const prep::Material glass = render_test::transmissive(film, 0.8f, prep::AlphaClass::Opaque, scene);
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.3, 0.4, 0.5 } });
        expect_cases(backend, std::move(scene), { { "film on glass", glass, shown } }, lights);
    }

    // The factor is red and the thickness green, from the least to the largest, whichever that is. Without
    // textures the largest counts.
    inline void iridescence_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const auto packed = mixed_scene::slot(add_texel(scene, { 0.6, 0.4, 0.9, 1.0 }, false));
        prep::TextureSlot green = packed;
        green.channel = static_cast<uint32_t>(prep::Channel::G);
        const Film largest = { .factor = 0.9, .ior = 1.5, .thickness = 600.0 };
        Shown shown;
        shown.metallic = 0.5;
        const prep::Material both = with_film(material_of(shown), largest, scene, packed, green, 100.0);
        const prep::Material falling = with_film(material_of(shown), largest, scene, {}, green, 900.0);
        const prep::Material factor = with_film(material_of(shown), largest, scene, packed, {}, 100.0);
        Shown textured = shown;
        textured.film = { .factor = 0.9 * 0.6, .ior = 1.5, .thickness = 300.0 };
        Shown thinner = shown;
        thinner.film = { .factor = 0.9, .ior = 1.5, .thickness = 780.0 };
        Shown weaker = shown;
        weaker.film = { .factor = 0.9 * 0.6, .ior = 1.5, .thickness = 600.0 };
        expect_cases(
            backend, scene,
            { { "film textures", both, textured },
              { "thinner where the texture is 1", falling, thinner },
              { "factor texture alone", factor, weaker } },
            front_lights()
        );
        shown.film = largest;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", both, shown } }, front_lights(), {}, look);
    }

    // KHR_materials_anisotropy on dielectric and metal: directions in the surface, each rule for the two
    // roughnesses at the ends of the roughness, and between the other layers.
    inline void anisotropy(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const Plane plane;
        const auto add = [&](const std::string &name, Shown shown, double strength, double rule, double rotation)
        {
            shown.brush = { .strength = strength, .rule = rule, .axis = plane.direction(rotation) };
            cases.push_back({ name, with_anisotropy(material_of(shown), shown.brush, rotation, scene), shown });
        };
        const Shown metal = { .metallic = 1.0, .roughness = 0.4 };
        for (const double rotation : { 0.0, 0.5, 1.6, -2.4 })
        {
            add("turned by " + std::to_string(rotation), metal, 0.7, 0.0, rotation);
        }
        add("on dielectric", {}, 0.8, 0.0, 0.8);
        add("weak", metal, 0.05, 0.0, 0.8);
        for (const double rule : { 0.0, 1.0, 2.0 })
        {
            for (const double roughness : { 0.0, 0.4, 1.0 })
            {
                add("rule " + std::to_string(rule) + " at roughness " + std::to_string(roughness),
                    { .metallic = 1.0, .roughness = roughness }, 1.0, rule, 0.8);
            }
            add("rule " + std::to_string(rule) + " at strength 0.5", metal, 0.5, rule, 0.8);
        }
        Shown all;
        all.metallic = 0.5;
        all.f0 = { 0.4, 0.2, 0.1 };
        all.specular_weight = 0.5;
        all.film = { .factor = 0.8, .ior = 1.6, .thickness = 350.0 };
        all.brush = { .strength = 0.6, .rule = 0.0, .axis = plane.direction(0.3) };
        all.sheen = { { 0.2, 0.7, 0.5 }, 0.5 };
        all.coat = { .factor = 0.8, .roughness = 0.4 };
        prep::Material m = with_specular(material_of(all), all.f0, all.specular_weight, scene);
        m = with_anisotropy(with_film(m, all.film, scene), all.brush, 0.3, scene);
        cases.push_back({ "with every layer", with_clearcoat(with_sheen(m, all.sheen, scene), all.coat, scene), all });
        // Off to one side too, where the turned lobes differ most.
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.8, 0.5, 0.5 }), { 0.3, 0.2, 0.4 } });
        expect_cases(backend, std::move(scene), cases, lights);
    }

    // Diffuse roughness on dielectrics and metals, between the other layers and over transmission, which the
    // rough lobe leaves as it is.
    inline void diffuse_roughness(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, Shown shown, double roughness)
        {
            shown.diffuse_roughness = roughness;
            cases.push_back({ name, with_diffuse_roughness(material_of(shown), roughness, scene), shown });
        };
        add("slightly rough", {}, 0.2);
        add("fully rough", {}, 1.0);
        add("white", { .base_color = { 1.0, 1.0, 1.0 } }, 1.0);
        add("rough metal", { .metallic = 1.0 }, 1.0);
        add("half metal", { .metallic = 0.5 }, 0.8);
        Shown all;
        all.metallic = 0.5;
        all.f0 = { 0.4, 0.2, 0.1 };
        all.specular_weight = 0.5;
        all.film = { .factor = 0.8, .ior = 1.6, .thickness = 350.0 };
        all.brush = { .strength = 0.6, .axis = Plane{}.direction(0.3) };
        all.diffuse_roughness = 0.9;
        all.sheen = { { 0.2, 0.7, 0.5 }, 0.5 };
        all.coat = { .factor = 0.8, .roughness = 0.4 };
        prep::Material m = with_specular(material_of(all), all.f0, all.specular_weight, scene);
        m = with_anisotropy(with_film(m, all.film, scene), all.brush, 0.3, scene);
        m = with_diffuse_roughness(m, 0.9, scene);
        cases.push_back({ "with every layer", with_clearcoat(with_sheen(m, all.sheen, scene), all.coat, scene), all });
        Shown glass;
        glass.diffuse_roughness = 1.0;
        glass.transmission = 0.4;
        const prep::Material rough = with_diffuse_roughness(material_of(glass), 1.0, scene);
        cases.push_back({ "over transmission", render_test::transmissive(rough, 0.4f, prep::AlphaClass::Opaque, scene),
                          glass });
        // Off to one side and from behind too, where the lobe differs most and does not reach.
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.9, 0.3, 0.3 }), { 0.6, 0.4, 0.5 } });
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.3, 0.4, 0.5 } });
        expect_cases(backend, std::move(scene), cases, lights);
    }

    // The lobe under an environment that is brighter on one side, on surfaces turned either way to it.
    inline void diffuse_roughness_environment(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.6, -0.4, 0.7 });
        std::vector<Case> cases;
        for (const double roughness : { 0.0, 0.5, 1.0 })
        {
            for (const bool tilted : { false, true })
            {
                Shown shown = { .diffuse_roughness = roughness, .specular_weight = 0.0 };
                prep::Material m = with_specular(material_of(shown), shown.f0, 0.0, scene);
                m = roughness > 0.0 ? with_diffuse_roughness(m, roughness, scene) : m;
                m.normal_texture = tilted ? map.slot : prep::TextureSlot{};
                shown.n = tilted ? map.normal : shown.n;
                cases.push_back({ "roughness " + std::to_string(roughness) + (tilted ? ", normal map" : ""), m, shown }
                );
            }
        }
        for (const double turn : { 0.0, 1.0, 2.5 })
        {
            expect_cases(backend, scene, cases, { .environment = 0.5, .sloped = true, .turn = turn });
        }
    }

    // One channel of the texture times the factor, which stays alone without textures.
    inline void diffuse_roughness_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const prep::TextureSlot red = mixed_scene::slot(add_texel(scene, { 0.6, 0.1, 0.9, 0.2 }, false));
        prep::TextureSlot alpha = red;
        alpha.channel = static_cast<uint32_t>(prep::Channel::A);
        Shown shown;
        const prep::Material by_red = with_diffuse_roughness(material_of(shown), 0.8, scene, red);
        const prep::Material by_alpha = with_diffuse_roughness(material_of(shown), 0.8, scene, alpha);
        Shown first = shown;
        first.diffuse_roughness = 0.8 * 0.6;
        Shown second = shown;
        second.diffuse_roughness = 0.8 * 0.2;
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.9, 0.3, 0.3 }), { 0.6, 0.4, 0.5 } });
        expect_cases(backend, scene, { { "red", by_red, first }, { "alpha", by_alpha, second } }, lights);
        shown.diffuse_roughness = 0.8;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", by_red, shown } }, lights, {}, look);
    }

    // Lights on both sides, straight and slanted, one of them close to the surface.
    inline Lights lights_around()
    {
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.9, 1.2, 1.5 } });
        lights.directional.push_back({ unit({ -0.9, 0.1, -0.2 }), { 1.5, 0.6, 0.3 } });
        return lights;
    }

    // KHR_materials_diffuse_transmission: the light of the far side in a color of its own, on dielectrics and
    // half metals, with every other layer, and in what specular transmission leaves.
    inline void diffuse_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, Shown shown, const Through &through)
        {
            shown.through = through;
            cases.push_back({ name, with_diffuse_transmission(material_of(shown), through, scene), shown });
        };
        const D3 red = { 0.9, 0.3, 0.1 };
        add("all of it", {}, { .factor = 1.0 });
        add("a part of it", {}, { .factor = 0.3, .color = red });
        add("smooth surface", { .roughness = 0.0 }, { .factor = 0.8, .color = red });
        add("ior 2.5", { .ior = 2.5, .f0 = { 0.18367, 0.18367, 0.18367 } }, { .factor = 0.8, .color = red });
        add("metal", { .metallic = 1.0 }, { .factor = 1.0, .color = red });
        add("half metal", { .metallic = 0.5 }, { .factor = 0.8, .color = red });
        add("glowing", { .emissive = { 0.1, 0.05, 0.02 } }, { .factor = 0.8, .color = red });
        for (const prep::AlphaClass alpha : { prep::AlphaClass::Mask, prep::AlphaClass::Blend })
        {
            add(alpha == prep::AlphaClass::Mask ? "masked" : "blended", {}, { .factor = 0.7, .color = red });
            cases.back().material.alpha_class = alpha;
        }
        Shown glass;
        glass.roughness = 0.4;
        glass.transmission = 0.6;
        glass.through = { .factor = 0.7, .color = red };
        const prep::Material clear =
            render_test::transmissive(material_of(glass), 0.6f, prep::AlphaClass::Opaque, scene);
        cases.push_back({ "after transmission", with_diffuse_transmission(clear, glass.through, scene), glass });
        Shown all;
        all.metallic = 0.3;
        all.f0 = { 0.4, 0.2, 0.1 };
        all.specular_weight = 0.5;
        all.film = { .factor = 0.8, .ior = 1.6, .thickness = 350.0 };
        all.brush = { .strength = 0.6, .axis = Plane{}.direction(0.3) };
        all.diffuse_roughness = 0.9;
        all.through = { .factor = 0.6, .color = red };
        all.sheen = { { 0.2, 0.7, 0.5 }, 0.5 };
        all.coat = { .factor = 0.8, .roughness = 0.4, .color = { 0.9, 0.7, 0.5 } };
        prep::Material m = with_specular(material_of(all), all.f0, all.specular_weight, scene);
        m = with_anisotropy(with_film(m, all.film, scene), all.brush, 0.3, scene);
        m = with_diffuse_transmission(with_diffuse_roughness(m, 0.9, scene), all.through, scene);
        cases.push_back({ "with every layer", with_clearcoat(with_sheen(m, all.sheen, scene), all.coat, scene), all });
        expect_cases(backend, scene, cases, lights_around());
        // Neither an environment nor lights of any other kind.
        expect_cases(backend, scene, cases, { .ambient = 0.5 });
        Lights no_environment = lights_around();
        no_environment.environment = 0.0;
        expect_cases(backend, scene, cases, no_environment);
    }

    // A white surface that lets all of the light through looks the same in even light as one that lets none,
    // and so does any mix of the two, also under a coat and a sheen.
    inline void diffuse_transmission_keeps_energy(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        for (const double factor : { 0.0, 0.5, 1.0 })
        {
            for (const bool layered : { false, true })
            {
                Shown shown;
                shown.base_color = { 1.0, 1.0, 1.0 };
                shown.sheen = layered ? Sheen{ { 0.2, 0.7, 0.5 }, 0.5 } : Sheen{};
                shown.coat = layered ? Coat{ .factor = 0.8, .roughness = 0.4 } : Coat{};
                prep::Material m = material_of(shown);
                m = factor > 0.0 ? with_diffuse_transmission(m, { .factor = factor }, scene) : m;
                m = layered ? with_clearcoat(with_sheen(m, shown.sheen, scene), shown.coat, scene) : m;
                cases.push_back({ "factor " + std::to_string(factor) + (layered ? ", layered" : ""), m, shown });
            }
        }
        expect_cases(backend, std::move(scene), cases, { .ambient = 0.3, .environment = 0.4 });
    }

    // The environment and the lights behind follow the normal map's normal, on both sides of the surface and in
    // a mirror.
    inline void diffuse_transmission_normals(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.6, -0.4, 0.7 });
        const Plane back{ .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, -1.0 } } };
        const Plane mirror{ .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, 1.0 } },
                            .mirrored = true };
        for (const Plane &plane : { Plane{}, back, mirror })
        {
            std::vector<Case> cases;
            for (const bool mapped : { false, true })
            {
                Shown shown;
                shown.specular_weight = 0.0;
                shown.through = { .factor = 0.7, .color = { 0.9, 0.3, 0.1 } };
                shown.n = plane.normal(mapped ? map.normal : D3{ 0.0, 0.0, 1.0 });
                prep::Material m = with_specular(material_of(shown), shown.f0, 0.0, scene);
                m = with_diffuse_transmission(m, shown.through, scene);
                m.normal_texture = mapped ? map.slot : prep::TextureSlot{};
                cases.push_back({ mapped ? "normal map" : "plain", m, shown });
            }
            Lights lights = lights_around();
            lights.sloped = true;
            lights.turn = 0.8;
            expect_cases(backend, scene, cases, lights, plane);
        }
    }

    // The volume attenuates the light over its thickness along the normal, in world units, whatever the
    // instance's scale and handedness. Glass over the same volume keeps its own path, along the refracted ray.
    inline void diffuse_transmission_volume(render::Backend &backend)
    {
        const D3 medium = { 0.8, 0.4, 0.2 };
        const prep::VolumeParams volume = { .thickness = 0.5f,
                                            .attenuation_distance = 1.5f,
                                            .attenuation_color = { 0.8f, 0.4f, 0.2f } };
        const auto expect = [&](double depth, const Plane &plane)
        {
            prep::PreparedScene scene;
            Shown shown;
            shown.through = { .factor = 0.7, .color = { 0.9, 0.8, 0.7 } };
            for (size_t c = 0; c < 3; ++c)
            {
                shown.through.attenuation.at(c) = std::pow(medium.at(c), depth / 1.5);
            }
            const prep::Material m = render_test::with_volume(material_of(shown), volume, scene);
            scene.transmission.volume = false;
            const Case cup = { "volume of depth " + std::to_string(depth),
                               with_diffuse_transmission(m, shown.through, scene), shown };
            expect_cases(backend, std::move(scene), { cup }, lights_around(), plane);
        };
        expect(0.5, {});
        expect(1.5, { .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 2.0, 0.0 }, D3{ 0.0, 0.0, 3.0 } }, .mirrored = true });
    }

    // The color comes from an sRGB image and the factor from its alpha, for which preparation asks no linear
    // view. Without textures the factors stay.
    inline void diffuse_transmission_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const uint32_t texture = add_texel(scene, { 0.8, 0.6, 0.2, 0.4 }, true);
        const Through factors = { .factor = 0.9, .color = { 0.9, 0.8, 0.7 } };
        Shown shown;
        const prep::Material both = with_diffuse_transmission(
            material_of(shown), factors, scene, mixed_scene::slot(texture), mixed_scene::slot(texture, prep::Channel::A)
        );
        const prep::Material part = with_diffuse_transmission(
            material_of(shown), factors, scene, {}, mixed_scene::slot(texture, prep::Channel::A)
        );
        Shown colored = shown;
        colored.through = { .factor = 0.9 * 0.4,
                            .color = { 0.9 * ref::srgb_decode(0.8), 0.8 * ref::srgb_decode(0.6),
                                       0.7 * ref::srgb_decode(0.2) } };
        Shown weighted = shown;
        weighted.through = { .factor = 0.9 * 0.4, .color = factors.color };
        expect_cases(
            backend, scene, { { "color and factor", both, colored }, { "factor alone", part, weighted } },
            lights_around()
        );
        shown.through = factors;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", both, shown } }, lights_around(), {}, look);
    }

    // The direction lies in the surface the normal map tilts, turns with the instance and keeps its place on
    // the surface's back and in a mirror. Without tangents the lobe is round, and a normal that faces away
    // from the eye still reflects.
    inline void anisotropy_directions(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.4, -0.1, 0.8 });
        constexpr double rotation = 0.6;
        const auto cases_on = [&](const std::string &where, const Plane &plane, const D3 &unmapped)
        {
            std::vector<Case> cases;
            for (const bool mapped : { false, true })
            {
                Shown shown = { .metallic = 0.5, .roughness = 0.4 };
                shown.brush = { .strength = 0.8, .axis = plane.direction(rotation) };
                prep::Material m = with_anisotropy(material_of(shown), shown.brush, rotation, scene);
                m.normal_texture = mapped ? map.slot : prep::TextureSlot{};
                shown.n = plane.normal(mapped && plane.tangents ? map.normal : unmapped);
                shown.brush.strength = plane.tangents ? shown.brush.strength : 0.0;
                cases.push_back({ where + (mapped ? ", normal map" : ""), m, shown });
            }
            return cases;
        };
        const auto expect = [&](const std::string &where, const Plane &plane, const D3 &unmapped)
        {
            const std::vector<Case> cases = cases_on(where, plane, unmapped);
            expect_cases(backend, scene, cases, front_lights(), plane);
        };
        const D3 up = { 0.0, 0.0, 1.0 };
        const double c = std::cos(0.7);
        const double s = std::sin(0.7);
        expect("front", {}, up);
        expect("turned", { .rows = { D3{ c, -s, 0.0 }, D3{ s, c, 0.0 }, up } }, up);
        expect("back", { .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, -1.0 } } }, up);
        expect(
            "mirror", { .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, 1.0 } }, .mirrored = true },
            up
        );
        expect("no tangents", { .tangents = false }, up);
        // A normal map adds its tilt to these normals, which the cases without one leave out.
        for (const D3 &normal :
             { unit({ 0.3, 0.2, 1.0 }), unit({ 1.0, 0.0, -0.1 }), unit({ 0.0, 1.0, -0.1 }), unit({ 1.0, 1.0, -0.4 }) })
        {
            const Plane smooth{ .vertex_normal = normal };
            const std::vector<Case> cases = { cases_on("vertex normals", smooth, normal).front() };
            expect_cases(backend, scene, cases, front_lights(), smooth);
        }
        frame::Look look;
        look.flat_shading = true;
        const Plane smooth{ .vertex_normal = unit({ 0.3, 0.2, 1.0 }) };
        std::vector<Case> flat = cases_on("flat shading", {}, up);
        expect_cases(backend, scene, flat, front_lights(), smooth, look);
    }

    // The background's weight takes what the stretched lobe leaves. The light from behind keeps the round lobe.
    inline void anisotropy_over_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        Shown shown;
        shown.roughness = 0.3;
        shown.f0 = { 0.5, 0.3, 0.2 };
        shown.transmission = 0.8;
        shown.brush = { .strength = 0.9, .axis = Plane{}.direction(0.4) };
        const prep::Material below = with_specular(material_of(shown), shown.f0, 1.0, scene);
        const prep::Material stretched = with_anisotropy(below, shown.brush, 0.4, scene);
        const prep::Material glass = render_test::transmissive(stretched, 0.8f, prep::AlphaClass::Opaque, scene);
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.3, 0.4, 0.5 } });
        expect_cases(backend, std::move(scene), { { "brushed glass", glass, shown } }, lights);
    }

    // The direction is red and green and the strength blue, or any channel where it is alone. Without textures
    // the strength and the rotation stay.
    inline void anisotropy_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const std::array<double, 4> texel = { 0.2, 0.9, 0.6, 0.4 };
        prep::TextureSlot blue = mixed_scene::slot(add_texel(scene, texel, false));
        blue.channel = static_cast<uint32_t>(prep::Channel::B);
        prep::TextureSlot alpha = blue;
        alpha.channel = static_cast<uint32_t>(prep::Channel::A);
        constexpr double rotation = 0.5;
        const double turned = rotation + std::atan2((2.0 * 230.0 / 255.0) - 1.0, (2.0 * 51.0 / 255.0) - 1.0);
        const Plane plane;
        const Brush factors = { .strength = 0.9, .axis = plane.direction(rotation) };
        Shown shown = { .metallic = 1.0, .roughness = 0.4 };
        const prep::Material directed = with_anisotropy(material_of(shown), factors, rotation, scene, blue, true);
        const prep::Material strength = with_anisotropy(material_of(shown), factors, rotation, scene, alpha);
        Shown by_texture = shown;
        by_texture.brush = { .strength = 0.9 * 0.6, .axis = plane.direction(turned) };
        Shown weaker = shown;
        weaker.brush = { .strength = 0.9 * 0.4, .axis = factors.axis };
        expect_cases(
            backend, scene,
            { { "direction and strength", directed, by_texture }, { "strength alone", strength, weaker } },
            front_lights()
        );
        shown.brush = factors;
        frame::Look look;
        look.textures = false;
        expect_cases(
            backend, scene, { { "no textures", directed, shown }, { "no strength texture", strength, shown } },
            front_lights(), {}, look
        );
    }

    // What a small light in a dark environment makes of brushed metal, along the brushing or across it. The
    // normals of a plane lean away from the light and the eye on both sides, evenly by the tangent of their
    // angle.
    struct Streak
    {
        std::vector<double> slopes; // the tangents, one for each pixel
        std::vector<double> image;  // the light each shows, up to a factor
        std::vector<double> exact;  // the same for a point light under the exact lobe
    };

    inline std::vector<Streak>
    streaks(render::Backend &backend, const std::vector<Shown> &metals, bool along, double steepest)
    {
        constexpr uint32_t width = 512;
        constexpr uint32_t height = 8;
        constexpr double yfov = 0.005;
        platform::ThreadPool pool(4);
        prep::PreparedScene scene;
        for (const Shown &m : metals)
        {
            scene.materials.push_back(with_anisotropy(material_of(m), m.brush, along ? 0.0 : PI / 2.0, scene));
        }
        frame::FrameDesc f = refraction_cases::frame_of();
        frame::View &view = f.view;
        view.projection = perspective_reverse_z(
            static_cast<float>(yfov), static_cast<float>(width) / static_cast<float>(height), refraction_cases::ZNEAR
        );
        const std::optional<mat4> inverse_projection = inverse(view.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        view.inverse_projection = *inverse_projection;
        view.render_width = view.output_width = width;
        view.render_height = view.output_height = height;
        const double half = 2.0 * std::tan(yfov / 2.0) * width / height;
        prep::PreparedMesh mesh = Plane{}.mesh();
        prep::PreparedPrimitive &p = mesh.primitives[0];
        const D3 lean = unit({ steepest * 10.0 / half, 0.0, 1.0 });
        for (size_t i = 0; i < 4; ++i)
        {
            const double side = p.positions[i].x < 0.0f ? -1.0 : 1.0;
            p.normals[i] = { static_cast<float>(side * lean[0]), 0.0f, static_cast<float>(lean[2]) };
        }
        scene.meshes = { std::move(mesh) };
        scene.brdf_table = prep::brdf_table(&pool);
        // Prepared once for both backends.
        static const prep::Environment light = render_test::environment_of(
            [](const render_test::Direction &d)
            {
                const double lit = d[2] > std::cos(0.02) ? 1.0 : 0.0;
                return render_test::Radiance{ lit, lit, lit };
            },
            pool, 512
        );
        scene.environments = { light };
        refraction_cases::upload(backend, scene);

        std::vector<Streak> out;
        for (uint32_t i = 0; i < metals.size(); ++i)
        {
            Streak streak;
            const ref::Stretch stretch =
                ref::stretch_of(metals[i].roughness, metals[i].brush.strength, metals[i].brush.rule);
            for (uint32_t x = 0; x < width; ++x)
            {
                const double slope = steepest * ((2.0 * (x + 0.5) / width) - 1.0);
                const D3 n = unit({ along ? slope : 0.0, along ? 0.0 : slope, 1.0 });
                ref::Stretch s = stretch;
                s.tangent = unit({ n[2], 0.0, -n[0] });
                s.bitangent = ref::cross(n, s.tangent);
                const D3 toward = { 0.0, 0.0, 1.0 };
                streak.slopes.push_back(slope);
                streak.exact.push_back(ref::stretched_lobe(s, n, toward, toward) * n[2]);
            }
            f.draws.clear();
            f.instances.clear();
            f.instance_nodes.clear();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
            f.instances[0] = Plane{}.transform();
            // The light covers 4e-4 pi steradians, more than the smoothest lobes, which show less of it than
            // this. Its brightest pixel should come out between a third and the whole of the codes.
            const double exact_peak = *std::ranges::max_element(streak.exact);
            double intensity = 0.5 / (exact_peak * 4e-4 * PI);
            for (int attempt = 0; attempt < 6; ++attempt)
            {
                f.look.environment_intensity = static_cast<float>(intensity);
                const Pixels image = refraction_cases::pixels_of(backend.render(f));
                streak.image.clear();
                for (uint32_t x = 0; x < width; ++x)
                {
                    streak.image.push_back(ref::srgb_decode(image.at(x, height / 2)[0] / 255.0));
                }
                const double peak = *std::ranges::max_element(streak.image);
                if (peak > 0.33 && peak < 1.0)
                {
                    break;
                }
                intensity *= peak < 1.0 ? 0.6 / std::max(peak, 0.01) : 0.25;
            }
            out.push_back(std::move(streak));
        }
        return out;
    }

    // The width at half the height of `values`, over `slopes`.
    inline double half_width(const std::vector<double> &slopes, const std::vector<double> &values)
    {
        const double half = *std::ranges::max_element(values) / 2.0;
        const auto above = [half](double v) { return v >= half; };
        const auto first = std::ranges::find_if(values, above) - values.begin();
        const auto back = values | std::views::reverse;
        const auto last = back.end() - std::ranges::find_if(back, above) - 1;
        return std::atan(slopes.at(static_cast<size_t>(last))) - std::atan(slopes.at(static_cast<size_t>(first)));
    }

    // A small light on brushed metal is one streak: it fades to both sides without gaps and is about as long and
    // as wide as the lobe.
    inline void anisotropy_streak(render::Backend &backend)
    {
        const auto metal = [](double roughness, double strength, double rule = 0.0)
        {
            Shown m = { .base_color = { 1.0, 1.0, 1.0 }, .metallic = 1.0, .roughness = roughness };
            m.brush = { .strength = strength, .rule = rule };
            return m;
        };
        const auto name = [](const Shown &m)
        {
            return "roughness " + std::to_string(m.roughness) + ", strength " + std::to_string(m.brush.strength) +
                   ", rule " + std::to_string(m.brush.rule);
        };
        std::vector<Shown> metals;
        for (const double roughness : { 0.05, 0.1, 0.2, 0.3, 0.38, 0.39, 0.395, 0.45, 0.55, 0.6 })
        {
            for (const double strength : { 0.3, 0.5, 0.8, 1.0 })
            {
                metals.push_back(metal(roughness, strength));
            }
        }
        for (const double roughness : { 0.03, 0.07, 0.1, 0.15 })
        {
            for (int strength = 5; strength <= 20; ++strength)
            {
                metals.push_back(metal(roughness, strength / 100.0));
            }
        }
        const std::vector<Streak> lengths = streaks(backend, metals, true, 1.7);
        for (size_t i = 0; i < metals.size(); ++i)
        {
            const std::vector<double> &image = lengths[i].image;
            std::vector<double> after(image.size());
            double most = 0.0;
            for (size_t x = image.size(); x-- > 0;)
            {
                most = std::max(most, image[x]);
                after[x] = most;
            }
            double before = 0.0;
            for (size_t x = 0; x < image.size(); ++x)
            {
                before = std::max(before, image[x]);
                const double around = std::min(before, after[x]);
                // Below that the codes are too coarse.
                if (around > 0.01 && image[x] < 0.75 * around)
                {
                    ASSERT_FAIL(
                        name(metals[i]) + ": " + std::to_string(image[x]) + " between " + std::to_string(before) +
                        " and " + std::to_string(after[x]) + " at slope " + std::to_string(lengths[i].slopes[x])
                    );
                }
            }
            ASSERT_TRUE(before > 0.33 && before < 1.0);
            // The weakest stretches are a few pixels long.
            if (metals[i].brush.strength >= 0.3)
            {
                const double ratio =
                    half_width(lengths[i].slopes, image) / half_width(lengths[i].slopes, lengths[i].exact);
                if (ratio < 0.7 || ratio > 1.5)
                {
                    ASSERT_FAIL(name(metals[i]) + ": " + std::to_string(ratio) + " times as long as the lobe");
                }
            }
        }

        metals = { metal(0.2, 0.5), metal(0.2, 1.0), metal(0.4, 0.5), metal(0.6, 0.8, 1.0), metal(0.6, 0.8, 2.0) };
        const std::vector<Streak> widths = streaks(backend, metals, false, 0.7);
        for (size_t i = 0; i < metals.size(); ++i)
        {
            const double ratio =
                half_width(widths[i].slopes, widths[i].image) / half_width(widths[i].slopes, widths[i].exact);
            // A blur between two of the cube's levels has the sharper one's peak, so half its height is close.
            if (ratio < 0.5 || ratio > 1.5)
            {
                ASSERT_FAIL(name(metals[i]) + ": " + std::to_string(ratio) + " times as wide as the lobe");
            }
        }
    }

    // KHR_materials_clearcoat over every kind of light the surface sends: a whole and a half coat, a rough
    // one, a colored one of another ior over emission, metal and the specular layer.
    inline void clearcoat(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, Shown shown, const Coat &coat)
        {
            shown.coat = coat;
            cases.push_back({ name, with_clearcoat(material_of(shown), coat, scene), shown });
        };
        add("coat", {}, { .factor = 1.0, .roughness = 0.2 });
        add("half coat", {}, { .factor = 0.5, .roughness = 0.2 });
        add("smooth coat", { .roughness = 0.9 }, { .factor = 1.0 });
        add("rough coat", { .roughness = 0.2 }, { .factor = 1.0, .roughness = 0.8 });
        add("coat on metal", { .metallic = 1.0 }, { .factor = 1.0, .roughness = 0.3 });
        // The coat's F0 stays its own, whatever the material's ior.
        add("coat on ior 2.5", { .ior = 2.5, .f0 = { 9.0 / 49.0, 9.0 / 49.0, 9.0 / 49.0 } },
            { .factor = 1.0, .roughness = 0.3 });
        add("colored coat over emission", { .emissive = { 0.1, 0.2, 0.3 } },
            { .factor = 0.75, .roughness = 0.3, .f0 = 0.2, .color = { 0.9, 0.5, 0.1 } });
        Shown both;
        both.f0 = { 0.3, 0.1, 0.02 };
        both.specular_weight = 0.5;
        both.coat = { .factor = 0.8, .roughness = 0.4 };
        const prep::Material specular = with_specular(material_of(both), both.f0, both.specular_weight, scene);
        cases.push_back({ "coat over the specular layer", with_clearcoat(specular, both.coat, scene), both });
        expect_cases(backend, std::move(scene), cases, front_lights());
    }

    // The coat scales the background's weight and the light from behind as it does the rest.
    inline void clearcoat_over_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        for (const D3 &color : { D3{ 1.0, 1.0, 1.0 }, D3{ 0.9, 0.5, 0.1 } })
        {
            Shown shown;
            shown.roughness = 0.4;
            shown.transmission = 0.8;
            shown.coat = { .factor = 0.75, .roughness = 0.2, .f0 = 0.3, .color = color };
            const prep::Material glass =
                render_test::transmissive(material_of(shown), 0.8f, prep::AlphaClass::Opaque, scene);
            cases.push_back({ "coated glass", with_clearcoat(glass, shown.coat, scene), shown });
        }
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 0.2, 0.3, -1.0 }), { 0.3, 0.4, 0.5 } });
        expect_cases(backend, std::move(scene), cases, lights);
    }

    // The factor is red and the roughness green of any image. Without textures the factors stay, and the
    // coat follows the surface.
    inline void clearcoat_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const auto packed = mixed_scene::slot(add_texel(scene, { 0.6, 0.4, 0.9, 1.0 }, false));
        prep::TextureSlot green = packed;
        green.channel = static_cast<uint32_t>(prep::Channel::G);
        const NormalMap map = normal_map(scene, { 0.3, 0.2, 0.9 });
        const Coat factors = { .factor = 0.9, .roughness = 0.8, .color = { 0.9, 0.7, 0.5 } };
        Shown shown;
        const prep::Material m = with_clearcoat(material_of(shown), factors, scene, { packed, green, map.slot });
        shown.coat = factors;
        shown.coat.factor *= 0.6;
        shown.coat.roughness *= 0.4;
        shown.coat.n = map.normal;
        expect_cases(backend, scene, { { "coat textures", m, shown } }, front_lights());
        shown.coat = factors;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", m, shown } }, front_lights(), {}, look);
    }

    // The base and the coat each follow their own normal map or the surface, also on back faces, in a
    // mirror, where the primitive has no tangents and under flat shading.
    inline void clearcoat_normals(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap base = normal_map(scene, { 0.4, -0.1, 0.8 });
        const NormalMap coat = normal_map(scene, { -0.2, 0.5, 0.9 }, 1.5);
        const auto cases_on = [&](const std::string &where, const Plane &plane, const D3 &unmapped)
        {
            std::vector<Case> cases;
            for (const bool base_mapped : { false, true })
            {
                for (const bool coat_mapped : { false, true })
                {
                    Shown shown;
                    shown.coat = { .factor = 1.0, .roughness = 0.3, .f0 = 0.3 };
                    prep::Material m = material_of(shown);
                    m.normal_texture = base_mapped ? base.slot : prep::TextureSlot{};
                    m = with_clearcoat(
                        m, shown.coat, scene, { .normal = coat_mapped ? coat.slot : prep::TextureSlot{} }
                    );
                    shown.n = plane.normal(base_mapped && plane.tangents ? base.normal : unmapped);
                    shown.coat.n = plane.normal(coat_mapped && plane.tangents ? coat.normal : unmapped);
                    cases.push_back({ where + (base_mapped ? ", base map" : "") + (coat_mapped ? ", coat map" : ""), m,
                                      shown });
                }
            }
            return cases;
        };
        const D3 up = { 0.0, 0.0, 1.0 };
        const Plane front;
        const Plane back{ .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, -1.0 } } };
        const Plane mirror{ .rows = { D3{ -1.0, 0.0, 0.0 }, D3{ 0.0, 1.0, 0.0 }, D3{ 0.0, 0.0, 1.0 } },
                            .mirrored = true };
        const Plane bare{ .tangents = false };
        const Plane smooth{ .tangents = false, .vertex_normal = unit({ 0.3, 0.2, 1.0 }) };
        const std::vector<Case> on_front = cases_on("front", front, up);
        const std::vector<Case> on_back = cases_on("back", back, up);
        const std::vector<Case> in_mirror = cases_on("mirror", mirror, up);
        const std::vector<Case> on_bare = cases_on("no tangents", bare, up);
        const std::vector<Case> on_smooth = cases_on("vertex normals", smooth, smooth.vertex_normal);
        const std::vector<Case> on_flat = cases_on("flat shading", smooth, up);
        expect_cases(backend, scene, on_front, front_lights(), front);
        expect_cases(backend, scene, on_back, front_lights(), back);
        expect_cases(backend, scene, in_mirror, front_lights(), mirror);
        expect_cases(backend, scene, on_bare, front_lights(), bare);
        expect_cases(backend, scene, on_smooth, front_lights(), smooth);
        frame::Look look;
        look.flat_shading = true;
        expect_cases(backend, scene, on_flat, front_lights(), smooth, look);
    }

    // A normal map at scale 0 changes nothing, also where the instance stretches normals that vary within
    // each triangle.
    inline void level_normal_maps(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.5, 0.5, 0.7 }, 0.0);
        Shown shown;
        shown.roughness = 0.3;
        shown.coat = { .factor = 1.0, .roughness = 0.2, .f0 = 0.1 };
        prep::Material mapped = material_of(shown);
        mapped.normal_texture = map.slot;
        scene.materials = { with_clearcoat(material_of(shown), shown.coat, scene),
                            with_clearcoat(mapped, shown.coat, scene),
                            with_clearcoat(material_of(shown), shown.coat, scene, { .normal = map.slot }) };
        mixed_scene::add_mesh(scene, mixed_scene::sphere(6, 8));
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        const Lights lights = front_lights();
        scene.environments = { render_test::uniform_environment(static_cast<float>(lights.environment), pool) };
        refraction_cases::upload(backend, scene);
        std::vector<std::vector<uint8_t>> images;
        for (uint32_t i = 0; i < scene.materials.size(); ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
            f.instances[0].rows = { vec4{ 1.2f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.2f, 0.0f, 0.0f },
                                    vec4{ 0.0f, 0.0f, 0.15f, -2.0f } };
            add_lights(f, lights);
            images.push_back(refraction_cases::pixels_of(backend.render(f)).rgba);
        }
        for (const size_t i : { 1U, 2U })
        {
            int largest = 0;
            for (size_t b = 0; b < images[0].size(); ++b)
            {
                largest = std::max(largest, std::abs(images[i][b] - images[0][b]));
            }
            ASSERT_TRUE(largest <= 1);
        }
    }

    // A triangle whose corners disagree about the handedness bends the bitangent one way or the other,
    // never by a part of it.
    inline void mixed_handedness(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.1, 0.5, 0.9 });
        Shown shown;
        shown.roughness = 0.3;
        prep::Material mapped = material_of(shown);
        mapped.normal_texture = map.slot;
        scene.materials = { mapped };
        for (const std::array<float, 4> &signs :
             { std::array{ 1.0f, 1.0f, 1.0f, 1.0f }, std::array{ -1.0f, -1.0f, -1.0f, -1.0f },
               std::array{ 1.0f, 1.0f, -1.0f, -1.0f } })
        {
            prep::PreparedMesh mesh = Plane{}.mesh();
            for (size_t i = 0; i < 4; ++i)
            {
                mesh.primitives[0].tangents[i].w = signs.at(i);
            }
            mixed_scene::add_mesh(scene, mesh.primitives[0]);
        }
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        const Lights lights = front_lights();
        scene.environments = { render_test::uniform_environment(static_cast<float>(lights.environment), pool) };
        refraction_cases::upload(backend, scene);
        std::vector<std::vector<uint8_t>> images;
        for (uint32_t i = 0; i < 3; ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, i, 0, frame::DrawClass::Opaque);
            f.instances[0].rows = Plane{}.transform().rows;
            add_lights(f, lights);
            images.push_back(refraction_cases::pixels_of(backend.render(f)).rgba);
        }
        const auto near = [&](size_t image, size_t pixel)
        {
            int largest = 0;
            for (size_t c = 0; c < 4; ++c)
            {
                largest = std::max(largest, std::abs(images[2][(pixel * 4) + c] - images[image][(pixel * 4) + c]));
            }
            return largest <= 1;
        };
        size_t right = 0;
        size_t left = 0;
        const size_t pixels = images[2].size() / 4;
        for (size_t p = 0; p < pixels; ++p)
        {
            const bool as_right = near(0, p);
            const bool as_left = near(1, p);
            ASSERT_TRUE(as_right != as_left);
            (as_right ? right : left) += 1;
        }
        ASSERT_TRUE(right > pixels / 4 && left > pixels / 4);
    }

    // A lightmap darkens the coat's light too, and an occlusion texture its indirect light.
    inline void clearcoat_occluded(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const uint32_t occlusion = add_texel(scene, { 0.4, 1.0, 1.0, 1.0 }, false);
        const uint32_t baked = add_texel(scene, { 0.8, 0.6, 0.4, 1.0 }, true);
        Shown shown;
        shown.occlusion = 0.4;
        shown.coat = { .factor = 1.0, .roughness = 0.3, .f0 = 0.4, .color = { 0.5, 0.9, 0.7 } };
        prep::Material m = material_of(shown);
        m.occlusion_texture = mixed_scene::slot(occlusion);
        m = with_clearcoat(m, shown.coat, scene);
        Case dark{ "occlusion", m, shown };
        add_layer(m, prep::Layer::Lightmap, prep::LightmapParams{ .texture = mixed_scene::slot(baked) }, scene);
        shown.lightmap = { ref::srgb_decode(0.8), ref::srgb_decode(0.6), ref::srgb_decode(0.4) };
        expect_cases(backend, std::move(scene), { std::move(dark), { "lightmap", m, shown } }, front_lights());
    }

    // The coat takes no light from behind the surface, which its own normal can lean toward, and none that
    // a caster blocks. Transmission takes the first.
    inline void clearcoat_in_shadow(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.0, 0.8, 0.6 });
        Shown shown;
        shown.roughness = 0.6;
        shown.coat = { .factor = 1.0, .roughness = 0.5, .f0 = 0.5 };
        const prep::Material opaque = with_clearcoat(material_of(shown), shown.coat, scene, { .normal = map.slot });
        const prep::Material glass = with_clearcoat(
            render_test::transmissive(material_of(shown), 0.7f, prep::AlphaClass::Opaque, scene), shown.coat, scene,
            { .normal = map.slot }
        );
        shown.coat.n = map.normal;
        Shown through = shown;
        through.transmission = 0.7;
        const std::vector<Case> cases = { { "opaque", opaque, shown }, { "glass", glass, through } };
        const D3 bright = { 2.0, 3.0, 4.0 };
        const D3 above = unit({ 0.0, 0.5, 1.0 });
        expect_cases(backend, scene, cases, { { { above, { 0.4, 0.5, 0.6 }, Shadow::Mapped } }, 0.1, 0.1 });
        expect_cases(backend, scene, cases, { { { above, bright, Shadow::Blocked } }, 0.1, 0.1 });
        expect_cases(backend, scene, cases, { { { unit({ 0.0, 1.0, -0.45 }), bright, Shadow::Mapped } }, 0.1, 0.1 });
    }

    // Under an environment lit only from above, a coat whose normal leans up mirrors the light and one
    // that follows the surface mirrors the dark, whatever the base's normal map says. The base is black.
    inline void clearcoat_mirrors_about_its_normal(render::Backend &backend)
    {
        constexpr double radiance = 5.0;
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.0, std::sin(0.7), std::cos(0.7) });
        const Coat coat = { .factor = 0.5 };
        prep::Material black =
            with_specular(material_of({ .base_color = { 0.0, 0.0, 0.0 } }), { 0.04, 0.04, 0.04 }, 0.0, scene);
        prep::Material leaning = with_clearcoat(black, coat, scene, { .normal = map.slot });
        prep::Material flat =
            with_specular(material_of({ .base_color = { 0.0, 0.0, 0.0 } }), { 0.04, 0.04, 0.04 }, 0.0, scene);
        flat.normal_texture = map.slot;
        flat = with_clearcoat(flat, coat, scene);
        scene.materials = { leaning, flat };
        const Plane plane;
        scene.meshes = { plane.mesh() };
        platform::ThreadPool pool(4);
        scene.brdf_table = prep::brdf_table(&pool);
        // Prepared once for both backends.
        static const prep::Environment environment = render_test::environment_of(
            [](const render_test::Direction &d)
            {
                const double sky = d[1] > 0.6 ? radiance : 0.0;
                return render_test::Radiance{ sky, sky, sky };
            },
            pool
        );
        scene.environments = { environment };
        refraction_cases::upload(backend, scene);
        const refraction_cases::Eye eye = refraction_cases::perspective_eye(1);
        for (uint32_t i = 0; i < 2; ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
            f.instances[0] = plane.transform();
            const Pixels image = refraction_cases::pixels_of(backend.render(f));
            for (uint32_t y = 12; y < HEIGHT; y += 8)
            {
                for (uint32_t x = 4; x < WIDTH; x += 8)
                {
                    const D3 r = unit(eye.ray(x + 0.5, y + 0.5)[1]);
                    const double n_dot_v = -ref::dot(map.normal, r);
                    const double lit = i == 0 ? radiance * ref::coat_weight(coat.factor, coat.f0, n_dot_v) : 0.0;
                    refraction_cases::expect_codes(
                        image.at(x, y), { lit, lit, lit }, 2,
                        (i == 0 ? "leaning coat at " : "flat coat at ") + std::to_string(x) + "," + std::to_string(y)
                    );
                }
            }
        }
    }

    // A coat or a sheen over a volume takes a near light from where it reaches the surface, not from where
    // the refracted ray leaves the volume. Everything under it is black.
    inline void layers_over_volume(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const Coat coat = { .factor = 1.0, .roughness = 0.5, .f0 = 0.5 };
        const Sheen sheen = { { 1.0, 1.0, 1.0 }, 0.6 };
        const auto black_glass = [&]
        {
            const Shown black = { .base_color = { 0.0, 0.0, 0.0 } };
            return refraction_cases::with_volume(
                with_specular(material_of(black), { 0.0, 0.0, 0.0 }, 0.0, scene), 1.5, scene
            );
        };
        scene.materials.push_back(with_clearcoat(black_glass(), coat, scene));
        scene.materials.push_back(with_sheen(black_glass(), sheen, scene));
        const Plane plane;
        scene.meshes = { plane.mesh() };
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        refraction_cases::upload(backend, scene);
        const refraction_cases::Eye eye = refraction_cases::perspective_eye(1);
        for (const uint32_t i : { 0U, 1U })
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Blend);
            f.instances[0] = plane.transform();
            frame::Light point;
            point.type = frame::LightType::Point;
            point.position = { 0.3f, 0.2f, -0.75f };
            point.radiance = { 1.0f, 1.0f, 1.0f };
            point.range = std::numeric_limits<float>::infinity();
            f.lights.push_back(point);
            const Pixels image = refraction_cases::pixels_of(backend.render(f));
            for (uint32_t y = 1; y < HEIGHT; y += 5)
            {
                for (uint32_t x = 1; x < WIDTH; x += 5)
                {
                    const D3 r = eye.ray(x + 0.5, y + 0.5)[1];
                    const D3 v = unit({ -r[0], -r[1], -r[2] });
                    const D3 to_light = { 0.3 - (2.0 * r[0]), 0.2 - (2.0 * r[1]), 1.25 };
                    const D3 l = unit(to_light);
                    const D3 h = unit({ l[0] + v[0], l[1] + v[1], l[2] + v[2] });
                    const double reflected = i == 0 ? ref::coat_weight(coat.factor, coat.f0, v[2]) *
                                                          ref::coat_direct(coat.roughness, l[2], v[2], h[2])
                                                    : ref::sheen_direct(sheen.roughness, v[2], l[2], h[2]);
                    const double lit = reflected / ref::dot(to_light, to_light);
                    refraction_cases::expect_codes(
                        image.at(x, y), { lit, lit, lit }, 1,
                        (i == 0 ? "coat at " : "sheen at ") + std::to_string(x) + "," + std::to_string(y)
                    );
                }
            }
        }
    }

    // The film and the brushed lobe of a metal under a point light, whose direction differs per pixel.
    inline void film_and_anisotropy_under_a_point_light(render::Backend &backend)
    {
        prep::PreparedScene scene;
        Shown filmed;
        filmed.film = { .factor = 1.0, .ior = 1.8, .thickness = 300.0 };
        Shown brushed = { .base_color = { 0.9, 0.7, 0.5 }, .metallic = 1.0, .roughness = 0.4 };
        brushed.brush = { .strength = 0.7 };
        const std::array<Shown, 2> shown = { filmed, brushed };
        scene.materials = { with_film(material_of(filmed), filmed.film, scene),
                            with_anisotropy(material_of(brushed), brushed.brush, 0.0, scene) };
        const Plane plane;
        scene.meshes = { plane.mesh() };
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        scene.brdf_table = table;
        refraction_cases::upload(backend, scene);
        const refraction_cases::Eye eye = refraction_cases::perspective_eye(1);
        for (uint32_t i = 0; i < shown.size(); ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
            f.instances[0] = plane.transform();
            frame::Light point;
            point.type = frame::LightType::Point;
            point.position = { 0.3f, 0.2f, -0.75f };
            point.radiance = { 1.0f, 1.0f, 1.0f };
            point.range = std::numeric_limits<float>::infinity();
            f.lights.push_back(point);
            const Pixels image = refraction_cases::pixels_of(backend.render(f));
            for (uint32_t y = 1; y < HEIGHT; y += 5)
            {
                for (uint32_t x = 1; x < WIDTH; x += 5)
                {
                    const D3 r = eye.ray(x + 0.5, y + 0.5)[1];
                    const D3 to_light = { 0.3 - (2.0 * r[0]), 0.2 - (2.0 * r[1]), 1.25 };
                    const double level = 1.0 / ref::dot(to_light, to_light);
                    const Lights here = { .directional = { { unit(to_light), { level, level, level } } } };
                    refraction_cases::expect_codes(
                        image.at(x, y), sent(shown.at(i), here, unit({ -r[0], -r[1], -r[2] }), *table).color, 1,
                        (i == 0 ? "film at " : "brushed metal at ") + std::to_string(x) + "," + std::to_string(y)
                    );
                }
            }
        }
    }

    // The smoothest coat reflects the environment and the lights as one of roughness 0.03, the least the
    // lobe takes.
    inline void clearcoat_roughness_floor(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<prep::Material> materials;
        for (const double roughness : { 0.0, 0.03, 0.1 })
        {
            const prep::Material black = with_specular(material_of({ .base_color = {} }), {}, 0.0, scene);
            materials.push_back(with_clearcoat(black, { .factor = 1.0, .roughness = roughness, .f0 = 1.0 }, scene));
        }
        scene.materials = materials;
        const Plane plane;
        scene.meshes = { plane.mesh() };
        platform::ThreadPool pool(4);
        scene.brdf_table = prep::brdf_table(&pool);
        // Prepared once for both backends.
        static const prep::Environment environment = render_test::environment_of(
            [](const render_test::Direction &d)
            {
                const double stripe = std::sin(40.0 * d[0]) > 0.0 ? 1.0 : 0.0;
                return render_test::Radiance{ stripe, stripe, stripe };
            },
            pool
        );
        scene.environments = { environment };
        refraction_cases::upload(backend, scene);
        std::vector<Pixels> images;
        for (uint32_t i = 0; i < materials.size(); ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
            f.instances[0] = plane.transform();
            add_lights(f, { { { unit({ 0.1, 0.1, 1.0 }), { 0.1, 0.1, 0.1 } } } });
            images.push_back(refraction_cases::pixels_of(backend.render(f)));
        }
        ASSERT_TRUE(images[0] == images[1]);
        ASSERT_TRUE(images[1] != images[2]);
    }

    // KHR_materials_sheen over every kind of light the surface sends, from below its least roughness to the
    // whole, and under a coat.
    inline void sheen(render::Backend &backend)
    {
        prep::PreparedScene scene;
        std::vector<Case> cases;
        const auto add = [&](const std::string &name, Shown shown, const Sheen &sheen)
        {
            shown.sheen = sheen;
            cases.push_back({ name, with_sheen(material_of(shown), sheen, scene), shown });
        };
        const D3 white = { 1.0, 1.0, 1.0 };
        const D3 colored = { 0.9, 0.4, 0.1 };
        add("white sheen", {}, { white, 0.5 });
        add("colored sheen", {}, { colored, 0.4 });
        add("smoothest sheen", {}, { white, 0.0 });
        add("roughest sheen", {}, { white, 1.0 });
        add("sheen on black", { .base_color = {} }, { white, 0.7 });
        add("sheen on metal", { .metallic = 1.0, .roughness = 0.3 }, { colored, 0.6 });
        add("sheen over emission", { .emissive = { 0.1, 0.2, 0.3 } }, { colored, 0.8 });
        Shown all;
        all.f0 = { 0.3, 0.1, 0.02 };
        all.specular_weight = 0.5;
        all.sheen = { { 0.2, 0.7, 0.5 }, 0.9 };
        all.coat = { .factor = 0.8, .roughness = 0.4, .f0 = 0.2, .color = { 0.9, 0.5, 0.1 } };
        const prep::Material below = with_specular(material_of(all), all.f0, all.specular_weight, scene);
        cases.push_back({ "sheen between specular and coat",
                          with_clearcoat(with_sheen(below, all.sheen, scene), all.coat, scene), all });
        // Off to the side too, where the lobe is strongest.
        Lights lights = front_lights();
        lights.directional.push_back({ unit({ 1.0, 0.2, 0.15 }), { 0.4, 0.5, 0.6 } });
        expect_cases(backend, scene, cases, lights);
        expect_cases(backend, scene, cases, { .directional = {}, .ambient = 0.5, .environment = 0.0 });
    }

    // The sheen dims the background's weight and the light from behind, and takes no light itself from
    // behind the surface or through a caster.
    inline void sheen_over_transmission(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.0, 0.8, 0.6 });
        Shown shown;
        shown.roughness = 0.4;
        shown.transmission = 0.8;
        shown.sheen = { { 0.9, 0.5, 0.2 }, 0.6 };
        const prep::Material glass =
            render_test::transmissive(material_of(shown), 0.8f, prep::AlphaClass::Opaque, scene);
        const prep::Material flat = with_sheen(glass, shown.sheen, scene);
        prep::Material leaning = with_sheen(
            render_test::transmissive(material_of(shown), 0.8f, prep::AlphaClass::Opaque, scene), shown.sheen, scene
        );
        leaning.normal_texture = map.slot;
        Shown tilted = shown;
        tilted.n = map.normal;
        const std::vector<Case> cases = { { "sheen on glass", flat, shown }, { "leaning sheen", leaning, tilted } };
        const D3 bright = { 1.0, 1.5, 2.0 };
        const D3 behind = unit({ 0.0, 1.0, -0.45 });
        const D3 above = unit({ 0.0, 0.5, 1.0 });
        expect_cases(
            backend, scene, cases, { { { behind, bright, Shadow::Mapped }, { above, { 0.4, 0.5, 0.6 } } }, 0.1, 0.1 }
        );
        expect_cases(backend, scene, cases, { { { above, bright, Shadow::Blocked } }, 0.1, 0.1 });
    }

    // The color comes from an sRGB image and the roughness from its alpha. Without textures the factors stay.
    inline void sheen_textures(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const uint32_t texture = add_texel(scene, { 0.8, 0.6, 0.2, 0.4 }, true);
        const Sheen factors = { { 1.0, 0.8, 0.9 }, 0.9 };
        Shown shown;
        const prep::Material both = with_sheen(
            material_of(shown), factors, scene, mixed_scene::slot(texture), mixed_scene::slot(texture, prep::Channel::A)
        );
        const prep::Material rough =
            with_sheen(material_of(shown), factors, scene, {}, mixed_scene::slot(texture, prep::Channel::A));
        shown.sheen = { { ref::srgb_decode(0.8), 0.8 * ref::srgb_decode(0.6), 0.9 * ref::srgb_decode(0.2) },
                        0.9 * 0.4 };
        Shown roughened = shown;
        roughened.sheen.color = factors.color;
        expect_cases(
            backend, scene, { { "sheen textures", both, shown }, { "roughness texture alone", rough, roughened } },
            front_lights()
        );
        shown.sheen = factors;
        frame::Look look;
        look.textures = false;
        expect_cases(backend, scene, { { "no textures", both, shown } }, front_lights(), {}, look);
    }

    // Occlusion darkens what the sheen reflects of the environment and the ambient light, and a lightmap
    // all of it.
    inline void sheen_occluded(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const uint32_t occlusion = add_texel(scene, { 0.4, 1.0, 1.0, 1.0 }, false);
        const uint32_t baked = add_texel(scene, { 0.8, 0.6, 0.4, 1.0 }, true);
        Shown shown;
        shown.occlusion = 0.4;
        shown.sheen = { { 1.0, 0.8, 0.6 }, 0.7 };
        prep::Material m = material_of(shown);
        m.occlusion_texture = mixed_scene::slot(occlusion);
        m = with_sheen(m, shown.sheen, scene);
        Case dark{ "occlusion", m, shown };
        add_layer(m, prep::Layer::Lightmap, prep::LightmapParams{ .texture = mixed_scene::slot(baked) }, scene);
        shown.lightmap = { ref::srgb_decode(0.8), ref::srgb_decode(0.6), ref::srgb_decode(0.4) };
        expect_cases(backend, std::move(scene), { std::move(dark), { "lightmap", m, shown } }, front_lights());
    }

    // A white sheen takes from a white surface what it adds, so in even light the surface stays as bright
    // as the light.
    inline void sheen_keeps_white(render::Backend &backend)
    {
        prep::PreparedScene scene;
        for (const double roughness : { 0.1, 0.5, 1.0 })
        {
            scene.materials.push_back(with_sheen(
                with_specular(material_of({ .base_color = { 1.0, 1.0, 1.0 } }), {}, 0.0, scene),
                { { 1.0, 1.0, 1.0 }, roughness }, scene
            ));
        }
        prep::PreparedPrimitive ball = mixed_scene::sphere(12, 16);
        ball.colors.clear();
        mixed_scene::add_mesh(scene, std::move(ball));
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        constexpr double level = 0.3;
        const double encoded = ref::srgb_encode(level);
        scene.environments = { render_test::uniform_environment(static_cast<float>(level), pool) };
        refraction_cases::upload(backend, scene);
        for (uint32_t i = 0; i < scene.materials.size(); ++i)
        {
            for (const bool ambient : { false, true })
            {
                frame::FrameDesc f = refraction_cases::frame_of({ encoded, encoded, encoded });
                refraction_cases::add_draw(f, 0, i, frame::DrawClass::Opaque);
                f.instances[0].rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                                        vec4{ 0.0f, 0.0f, 1.0f, -2.0f } };
                if (ambient)
                {
                    f.look.environment_intensity = 0.0f;
                    add_lights(f, { .directional = {}, .ambient = level, .environment = 0.0 });
                }
                const Pixels image = refraction_cases::pixels_of(backend.render(f));
                for (uint32_t y = 8; y < HEIGHT - 8; y += 3)
                {
                    for (uint32_t x = 8; x < WIDTH - 8; x += 3)
                    {
                        const D3 want = { level, level, level };
                        refraction_cases::expect_codes(
                            image.at(x, y), want, 1,
                            "material " + std::to_string(i) + (ambient ? ", ambient light at " : ", environment at ") +
                                std::to_string(x) + "," + std::to_string(y)
                        );
                    }
                }
            }
        }
    }

    // Points and lines have no tangents: a coat's normal map does nothing on them, and the coat faces the
    // eye as the element does. The film and the sheen under it do too, and the base's lobe stays round.
    inline void layers_on_points_and_lines(render::Backend &backend)
    {
        prep::PreparedScene scene;
        const NormalMap map = normal_map(scene, { 0.4, 0.4, 0.8 });
        Shown shown;
        shown.film = { .factor = 1.0, .ior = 1.8, .thickness = 300.0 };
        shown.sheen = { { 0.8, 0.6, 0.4 }, 0.6 };
        shown.coat = { .factor = 1.0, .roughness = 0.4, .f0 = 0.3 };
        const prep::Material film = with_film(material_of(shown), shown.film, scene);
        const prep::Material brushed = with_anisotropy(film, { .strength = 0.8 }, 0.0, scene);
        scene.materials = {
            with_clearcoat(with_sheen(brushed, shown.sheen, scene), shown.coat, scene, { .normal = map.slot })
        };
        prep::PreparedPrimitive point;
        point.topology = scene::Topology::Points;
        point.positions = { { 0.0f, 0.0f, -2.0f } };
        prep::PreparedPrimitive line;
        line.topology = scene::Topology::Lines;
        line.positions = { { -1.0f, 0.0f, -2.0f }, { 1.0f, 0.0f, -2.0f } };
        line.indices = { 0, 1 };
        for (prep::PreparedPrimitive *p : { &point, &line })
        {
            p->uvs.emplace_back(p->positions.size(), vec2{ 0.5f, 0.5f });
            mixed_scene::add_mesh(scene, *p);
        }
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        scene.brdf_table = table;
        const Lights lights = front_lights();
        scene.environments = { render_test::uniform_environment(static_cast<float>(lights.environment), pool) };
        refraction_cases::upload(backend, scene);
        for (uint32_t i = 0; i < 2; ++i)
        {
            frame::FrameDesc f = refraction_cases::frame_of();
            refraction_cases::add_draw(f, i, 0, i == 0 ? frame::DrawClass::Points : frame::DrawClass::Lines);
            f.draws[0].size = 20.0f;
            add_lights(f, lights);
            const Sent s = sent(shown, lights, { 0.0, 0.0, 1.0 }, *table);
            refraction_cases::expect_codes(
                refraction_cases::pixels_of(backend.render(f)).at(WIDTH / 2, HEIGHT / 2), s.color, 1,
                i == 0 ? "point" : "line"
            );
        }
    }
} // namespace material_layer_cases
