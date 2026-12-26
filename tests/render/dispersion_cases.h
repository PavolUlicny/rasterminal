#pragma once

// The checks of glass that splits light into colors, alike on both backends (test_cpu_refraction.cpp and
// test_gpu_transparency.cpp). In an orthographic view a flat tilted slab moves what lies behind it by the same
// distance at every pixel. So a dispersing slab's image is that of the same slab without dispersion, spread
// along the line from red's offset to blue's, which the reference does with many more samples.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/scene/scene.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/refraction_cases.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

namespace dispersion_cases
{
    using namespace refraction_cases; // NOLINT(google-build-using-namespace): these checks extend that header's

    inline constexpr double TILT = 0.5;
    inline constexpr D3 VIEW = { 0.0, 0.0, 1.0 }; // toward the eye

    struct Slab
    {
        uint32_t width = 160;
        uint32_t height = 160;
        double shift = 25.0; // green's offset in pixels, whole along both axes at the azimuth

        double strength = 0.0;                        // of the dispersion
        std::array<double, 2> azimuth = { 0.6, 0.8 }; // the way the slab tilts
        double ior = 1.5;
        double roughness = 0.0;
        // How much the slab's instance stretches it along its x, which gives rays at other angles other lengths.
        double stretch = 1.0;
        std::array<float, 3> attenuation = { 1.0f, 1.0f, 1.0f };
        double attenuation_distance = 0.0;

        [[nodiscard]] double pixel() const { return 4.0 / std::max(width, height); }
        [[nodiscard]] double half_height() const { return pixel() * height / 2.0; }

        // The rows of the rotation that turns +Z to the slab's normal.
        [[nodiscard]] std::array<D3, 3> rotation() const
        {
            const double c = std::cos(TILT);
            const double s = std::sin(TILT);
            const auto [ca, sa] = azimuth;
            return { D3{ ca * c, -sa, ca * s }, D3{ sa * c, ca, sa * s }, D3{ -s, 0.0, c } };
        }

        // The way of the ray refracted at `n` and its length per unit of thickness.
        struct Ray
        {
            D3 direction{};
            double length = 0.0;
        };
        [[nodiscard]] Ray ray(double n) const
        {
            const std::array<D3, 3> r = rotation();
            const D3 d = ref::refraction_direction({ r[0][2], r[1][2], r[2][2] }, VIEW, n);
            D3 local{};
            for (size_t c = 0; c < 3; ++c)
            {
                local.at(c) = (r[0].at(c) * d[0]) + (r[1].at(c) * d[1]) + (r[2].at(c) * d[2]);
            }
            local[0] /= stretch;
            return { d, 1.0 / std::sqrt(ref::dot(local, local)) };
        }
        [[nodiscard]] double thickness() const
        {
            const Ray green = ray(1.5);
            return shift * pixel() / (green.length * std::hypot(green.direction[0], green.direction[1]));
        }

        [[nodiscard]] double spread() const { return (ior - 1.0) * 0.025 * strength; }
        // The offset in pixels of light that refracts at `n`, from green's.
        [[nodiscard]] std::array<double, 2> offset(double n) const
        {
            const Ray at = ray(n);
            const Ray green = ray(ior);
            const double scale = thickness() / pixel();
            return { ((at.direction[0] * at.length) - (green.direction[0] * green.length)) * scale,
                     -((at.direction[1] * at.length) - (green.direction[1] * green.length)) * scale };
        }
        // The share of light the volume lets through where channel c refracts, over that where green does.
        [[nodiscard]] double attenuation_ratio(size_t c) const
        {
            if (attenuation_distance == 0.0)
            {
                return 1.0;
            }
            const double n = ior + (spread() * (static_cast<double>(c) - 1.0));
            const double further = (ray(n).length - ray(ior).length) * thickness();
            return std::pow(static_cast<double>(attenuation.at(c)), further / attenuation_distance);
        }
    };

    // White lines on black behind the slab, 2 pixels wide.
    inline prep::PreparedMesh lines(const Slab &slab)
    {
        prep::PreparedPrimitive p;
        const auto add = [&p](double x0, double y0, double x1, double y1)
        {
            const auto first = static_cast<uint32_t>(p.positions.size());
            const auto at = [](double x, double y)
            { return vec3{ static_cast<float>(x), static_cast<float>(y), -20.0f }; };
            p.positions.insert(p.positions.end(), { at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1) });
            p.normals.insert(p.normals.end(), 4, vec3{ 0.0f, 0.0f, 1.0f });
            p.indices.insert(p.indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
        };
        const double px = slab.pixel();
        for (int k = -60; k <= 60; ++k)
        {
            const double at = ((k * 41.0) + (k % 3 * 5.0)) * px;
            add(at, -4.0, at + (2.0 * px), 4.0);
            add(-4.0, at + (9.0 * px), 4.0, at + (11.0 * px));
        }
        p.vertex_count = static_cast<uint32_t>(p.positions.size());
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    inline prep::Material glass_of(const Slab &slab, prep::PreparedScene &scene)
    {
        prep::Material m = dielectric(WHITE, slab.roughness);
        m.ior = static_cast<float>(slab.ior);
        m = with_volume(m, slab.thickness(), scene, slab.attenuation, slab.attenuation_distance);
        if (slab.strength > 0.0)
        {
            render_test::add_layer(
                m, prep::Layer::Dispersion, prep::DispersionParams{ static_cast<float>(slab.strength) }, scene
            );
            scene.transmission.dispersion = true;
        }
        scene.transmission.max_blur = std::max(scene.transmission.max_blur, static_cast<float>(slab.roughness));
        return m;
    }

    inline frame::FrameDesc orthographic_frame(const Slab &slab)
    {
        frame::FrameDesc f = frame_of();
        frame::View &v = f.view;
        v.projection = orthographic_reverse_z(
            static_cast<float>(slab.half_height()), static_cast<float>(slab.width) / static_cast<float>(slab.height),
            0.1f, 100.0f
        );
        v.projection_kind = scene::Projection::Orthographic;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.znear = 0.1f;
        v.render_width = v.output_width = slab.width;
        v.render_height = v.output_height = slab.height;
        f.scene_diameter = 32.0f;
        return f;
    }

    // Draws mesh `mesh`, a square around the origin, as the slab.
    inline void add_slab(frame::FrameDesc &f, const Slab &slab, uint32_t mesh, uint32_t material)
    {
        add_draw(f, mesh, material, frame::DrawClass::Blend);
        const std::array<D3, 3> r = slab.rotation();
        for (size_t i = 0; i < 3; ++i)
        {
            f.instances.back().rows.at(i) = { static_cast<float>(r.at(i)[0] * slab.stretch),
                                              static_cast<float>(r.at(i)[1]), static_cast<float>(r.at(i)[2]),
                                              i == 2 ? -10.0f : 0.0f };
        }
    }

    inline Pixels image_of(render::Backend &backend, const Slab &slab, float unrelated_blur = 0.0f)
    {
        platform::ThreadPool pool(1);
        static const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        prep::PreparedScene scene;
        scene.meshes = { lines(slab), square(0.0, 40.0) };
        scene.transmission.max_blur = unrelated_blur;
        scene.materials.push_back(unlit({ 0.75, 0.75, 0.75 }));
        scene.materials.push_back(glass_of(slab, scene));
        scene.brdf_table = table;
        upload(backend, scene);
        frame::FrameDesc f = orthographic_frame(slab);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_slab(f, slab, 1, 1);
        return pixels_of(backend.render(f));
    }

    // Channel `c` of the image between its pixels.
    inline double linear_at(const std::vector<D3> &image, const Slab &slab, double x, double y, size_t c)
    {
        const auto x0 = static_cast<size_t>(x);
        const auto y0 = static_cast<size_t>(y);
        const double fx = x - static_cast<double>(x0);
        const double fy = y - static_cast<double>(y0);
        const auto at = [&](size_t i, size_t j) { return image[((y0 + j) * slab.width) + x0 + i].at(c); };
        return ((((1.0 - fx) * at(0, 0)) + (fx * at(1, 0))) * (1.0 - fy)) +
               ((((1.0 - fx) * at(0, 1)) + (fx * at(1, 1))) * fy);
    }

    // The slab's image is the undispersed one spread over the spectrum: from a fraction of a pixel, where the
    // effect fades in, over spreads with a sample per pixel to those that read blurred levels, through rough
    // glass, where red would refract below an index of 1, with an attenuation of its own per color, and with a
    // small spread a thousand pixels away.
    inline void spectrum(render::Backend &backend)
    {
        struct Case
        {
            Slab slab;
            double tolerance = 0.0; // of a linear channel
        };
        const std::array<float, 3> tinted = { 0.2f, 0.5f, 0.3f };
        const std::vector<Case> cases = {
            { { .strength = 0.0 }, 0.0 },
            { { .strength = 0.4 }, 0.01 },
            { { .strength = 0.8 }, 0.015 },
            { { .strength = 4.0 }, 0.045 },
            { { .strength = 12.0 }, 0.08 },
            { { .shift = 40.0, .strength = 16.0 }, 0.045 },
            { { .shift = 40.0, .strength = 30.0 }, 0.1 },
            { { .strength = 12.0, .roughness = 0.4 }, 0.025 },
            { { .strength = 12.0, .ior = 1.001 }, 0.002 },
            { { .strength = 60.0, .ior = 1.2 }, 0.045 },
            { { .strength = 12.0, .stretch = 0.25, .attenuation = tinted, .attenuation_distance = 4.0 }, 0.025 },
            { { .width = 2400, .height = 16, .shift = 1200.0, .strength = 0.1, .azimuth = { 1.0, 0.0 } }, 0.045 },
        };
        for (const Case &test : cases)
        {
            const Slab &slab = test.slab;
            Slab still = slab;
            still.strength = 0.0;
            const Pixels plain = image_of(backend, still);
            const Pixels got = image_of(backend, slab);
            std::vector<D3> green;
            green.reserve(size_t{ slab.width } * slab.height);
            for (uint32_t y = 0; y < slab.height; ++y)
            {
                for (uint32_t x = 0; x < slab.width; ++x)
                {
                    green.push_back(decoded(plain.at(x, y)));
                }
            }
            const std::array<double, 2> red = slab.offset(std::max(slab.ior - slab.spread(), 1.0));
            const std::array<double, 2> blue = slab.offset(slab.ior + slab.spread());
            const double span = std::hypot(blue[0] - red[0], blue[1] - red[1]);
            const double share = std::clamp((span - 0.25) / 0.25, 0.0, 1.0);
            constexpr int samples = 400;
            const auto at = [&](int i)
            {
                const double t = (4.0 * (i + 0.5) / samples) - 2.0;
                return std::array{ t, ref::spectrum_offset(red[0], blue[0], t),
                                   ref::spectrum_offset(red[1], blue[1], t) };
            };
            const auto reach = [&](size_t axis)
            {
                return static_cast<uint32_t>(
                           std::ceil(std::max(std::abs(at(0).at(axis)), std::abs(at(samples - 1).at(axis))))
                       ) +
                       1;
            };
            const uint32_t margin_x = reach(1);
            const uint32_t margin_y = reach(2);
            double worst = 0.0;
            double change = 0.0;
            uint32_t checked = 0;
            for (uint32_t y = margin_y; y + margin_y < slab.height; ++y)
            {
                for (uint32_t x = margin_x; x + margin_x < slab.width; ++x)
                {
                    const D3 shown = decoded(got.at(x, y));
                    D3 want{};
                    for (int i = 0; i < samples && share > 0.0; ++i)
                    {
                        const auto [t, dx, dy] = at(i);
                        const D3 light = ref::spectrum_color(i, samples);
                        for (size_t c = 0; c < 3; ++c)
                        {
                            if (light.at(c) > 0.0)
                            {
                                want.at(c) += light.at(c) * (4.0 / samples) * linear_at(green, slab, x + dx, y + dy, c);
                            }
                        }
                    }
                    const D3 &own = green[(size_t{ y } * slab.width) + x];
                    for (size_t c = 0; c < 3; ++c)
                    {
                        const double seen = own.at(c) + ((want.at(c) - own.at(c)) * share);
                        worst = std::max(worst, std::abs(shown.at(c) - (seen * slab.attenuation_ratio(c))));
                        change = std::max(change, std::abs(shown.at(c) - own.at(c)));
                    }
                    ++checked;
                }
            }
            if (worst > test.tolerance)
            {
                ASSERT_FAIL(
                    "case " + std::to_string(&test - cases.data()) + " with a span of " + std::to_string(span) +
                    " pixels is off by " + std::to_string(worst)
                );
            }
            ASSERT_TRUE(checked > 4000);
            ASSERT_TRUE(share == 0.0 || change > 0.03);
        }
    }

    // Light from behind takes the way of green through rough glass, and the volume attenuates each color along
    // that color's own.
    inline void lights(render::Backend &backend)
    {
        const auto image = [&](const Slab &slab)
        {
            platform::ThreadPool pool(1);
            static const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
            prep::PreparedScene scene;
            scene.meshes = { square(0.0, 40.0) };
            scene.materials.push_back(glass_of(slab, scene));
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = orthographic_frame(slab);
            const vec3 sun = { 3.0f, 3.0f, 3.0f };
            const vec3 lamp = { 60.0f, 60.0f, 60.0f };
            f.lights = {
                { .type = frame::LightType::Directional, .radiance = sun, .direction = { 0.0f, 0.0f, 1.0f } },
                { .type = frame::LightType::Point, .radiance = lamp, .position = { 0.5f, 0.0f, -16.0f } },
            };
            add_slab(f, slab, 0, 0);
            return pixels_of(backend.render(f));
        };
        Slab slab{ .shift = 40.0, .roughness = 0.5, .stretch = 0.25 };
        Slab split = slab;
        split.strength = 30.0;
        ASSERT_TRUE(image(split) == image(slab));
        slab.attenuation = split.attenuation = { 0.2f, 0.5f, 0.3f };
        slab.attenuation_distance = split.attenuation_distance = 4.0;
        const Pixels still = image(slab);
        const Pixels got = image(split);
        for (const size_t c : { size_t{ 0 }, size_t{ 2 } })
        {
            ASSERT_TRUE(std::abs(split.attenuation_ratio(c) - 1.0) > 0.08);
        }
        uint32_t lit = 0;
        for (uint32_t y = 0; y < slab.height; y += 8)
        {
            for (uint32_t x = 0; x < slab.width; x += 8)
            {
                const D3 own = decoded(still.at(x, y));
                const D3 shown = decoded(got.at(x, y));
                for (size_t c = 0; c < 3; ++c)
                {
                    // Both images hold 8-bit codes, whose steps grow with the light.
                    const double want = own.at(c) * split.attenuation_ratio(c);
                    ASSERT_NEAR(shown.at(c), want, 0.004 + (0.02 * want));
                }
                lit += own[0] > 0.15 && own[2] > 0.15 ? 1U : 0U;
            }
        }
        ASSERT_TRUE(lit > 50);
    }

    // A blur elsewhere in the scene changes nothing: the levels that spreads read are there with or without it.
    inline void unrelated_blur(render::Backend &backend)
    {
        const Slab slab{ .shift = 40.0, .strength = 30.0 };
        ASSERT_TRUE(image_of(backend, slab) == image_of(backend, slab, 1.0f));
    }

    // Glass that does not disperse looks the same with glass that does right beside it, in the same tiles.
    inline void beside_plain_glass(render::Backend &backend)
    {
        const Slab plain{ .azimuth = { 1.0, 0.0 } };
        Slab split = plain;
        split.strength = 30.0;
        const auto image = [&](bool both)
        {
            platform::ThreadPool pool(1);
            prep::PreparedScene scene;
            // The slabs lie in one plane and meet in the middle.
            scene.meshes = { lines(plain), square(0.0, 4.0, 4.0), square(0.0, 4.0, -4.0) };
            scene.materials.push_back(unlit({ 0.75, 0.75, 0.75 }));
            scene.materials.push_back(glass_of(plain, scene));
            scene.brdf_table = prep::brdf_table(&pool);
            if (both)
            {
                scene.materials.push_back(glass_of(split, scene));
            }
            upload(backend, scene);
            frame::FrameDesc f = orthographic_frame(plain);
            add_draw(f, 0, 0, frame::DrawClass::Opaque);
            if (both)
            {
                add_slab(f, split, 2, 2);
            }
            add_slab(f, plain, 1, 1);
            return pixels_of(backend.render(f));
        };
        const Pixels alone = image(false);
        const Pixels got = image(true);
        uint32_t split_pixels = 0;
        for (uint32_t y = 0; y < plain.height; ++y)
        {
            for (uint32_t x = 0; x < plain.width; ++x)
            {
                if (x > plain.width / 2)
                {
                    ASSERT_TRUE(got.at(x, y) == alone.at(x, y));
                }
                else if (x < plain.width / 2)
                {
                    const auto color = got.at(x, y);
                    split_pixels += color[0] != color[2] ? 1U : 0U;
                }
            }
        }
        ASSERT_TRUE(split_pixels > 2000);
    }

    // Samples that land on something in front of the slab show the wall at the pixel in its place, as the one
    // read of other glass does.
    inline void in_front(render::Backend &backend)
    {
        const Slab slab{ .shift = 40.0, .strength = 12.0, .azimuth = { 1.0, 0.0 } };
        platform::ThreadPool pool(1);
        prep::PreparedScene scene;
        // A plate over the right half, which the offsets of the pixels left of it reach.
        scene.meshes = { square(-20.0), square(-1.0, 4.0, 4.0), square(0.0, 40.0) };
        scene.materials.push_back(unlit({ 0.5, 0.5, 0.5 }));
        scene.materials.push_back(unlit(WHITE));
        scene.materials.push_back(glass_of(slab, scene));
        scene.brdf_table = prep::brdf_table(&pool);
        upload(backend, scene);
        frame::FrameDesc f = orthographic_frame(slab);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 1, frame::DrawClass::Opaque);
        add_slab(f, slab, 2, 2);
        const Pixels image = pixels_of(backend.render(f));
        // From here the slab shows the wall alone.
        const D3 clear = decoded(image.at(8, slab.height / 2));
        uint32_t beside = 0;
        for (uint32_t x = 8; x < slab.width / 2; ++x)
        {
            const D3 shown = decoded(image.at(x, slab.height / 2));
            for (size_t c = 0; c < 3; ++c)
            {
                // Between the plate's last pixel and the next, a sample can show a part of the plate.
                ASSERT_NEAR(shown.at(c), clear.at(c), 0.02);
            }
            beside += x + 40 > slab.width / 2 ? 1U : 0U;
        }
        ASSERT_TRUE(beside >= 39);
    }

    // Where the ray of one color would end behind the eye, all of them take green's offset.
    inline void behind_the_eye(render::Backend &backend)
    {
        constexpr uint32_t n = 256;
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const double turn = 40.0 * std::numbers::pi / 180.0;
        const D3 normal = { -std::cos(turn), 0.0, -std::sin(turn) };
        constexpr double thickness = 40.0;
        constexpr double strength = 30.0;
        const double half_x = std::tan(std::numbers::pi / 3.0);
        const auto image = [&](double dispersion)
        {
            prep::PreparedScene scene;
            // The pixels of interest look left of its split, and green's offset takes them right of it.
            add_wall(scene, -10.0, 15.4, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
            scene.meshes.push_back(square(0.0, 40.0));
            prep::Material m = with_volume(dielectric(WHITE), thickness, scene);
            if (dispersion > 0.0)
            {
                render_test::add_layer(
                    m, prep::Layer::Dispersion, prep::DispersionParams{ static_cast<float>(dispersion) }, scene
                );
            }
            scene.transmission.dispersion = dispersion > 0.0;
            scene.materials.push_back(m);
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = frame_of();
            frame::View &v = f.view;
            v.projection = perspective_reverse_z(static_cast<float>(std::numbers::pi * 2.0 / 3.0), 1.0f, ZNEAR);
            v.inverse_projection = inverse(v.projection).value();
            v.render_width = v.output_width = n;
            v.render_height = v.output_height = n;
            add_draw(f, 0, 0, frame::DrawClass::Opaque);
            add_draw(f, 1, 1, frame::DrawClass::Opaque);
            add_draw(f, 2, 2, frame::DrawClass::Blend);
            // Its +Z turns to the normal, one unit in front of the eye along x.
            const auto c = static_cast<float>(std::cos(turn));
            const auto s = static_cast<float>(std::sin(turn));
            f.instances.back().rows = { vec4{ -s, 0.0f, -c, 1.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                                        vec4{ c, 0.0f, -s, -1.0f } };
            return pixels_of(backend.render(f));
        };
        const Pixels still = image(0.0);
        const Pixels split = image(strength);
        uint32_t fallback = 0;
        const D3 at = { 1.0, 0.0, -1.0 };
        for (uint32_t x = 0; x < n; ++x)
        {
            const D3 r = { (((x + 0.5) / n * 2.0) - 1.0) * half_x, 0.0, -1.0 };
            const double t = ref::dot(at, normal) / ref::dot(r, normal);
            const double length = std::sqrt(ref::dot(r, r));
            const D3 v = { -r[0] / length, -r[1] / length, -r[2] / length };
            if (t <= 0.0 || ref::dot(v, normal) <= 0.01)
            {
                continue;
            }
            // How far in front of the eye each color's ray ends, over how far the slab is.
            const auto ahead = [&](double sign)
            {
                const double ior = IOR + (sign * 0.5 * 0.025 * strength);
                return 1.0 - (ref::refraction_direction(normal, v, ior)[2] * thickness / t);
            };
            if (ahead(0.0) > 0.01 && ahead(1.0) < -0.01)
            {
                ASSERT_TRUE(split.at(x, n / 2) == still.at(x, n / 2));
                ++fallback;
            }
        }
        ASSERT_TRUE(fallback > 20);
    }
} // namespace dispersion_cases
