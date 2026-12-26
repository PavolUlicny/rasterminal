#pragma once

// The scenes, references and checks of the refraction tests, which run alike on both backends
// (test_cpu_refraction.cpp and test_gpu_transparency.cpp), and the world-space scene builders of
// the GPU transparency tests: an eye at the origin looking down -Z over a WIDTH x HEIGHT render,
// unit squares and wall halves in planes of constant z, and the reference of where a smooth slab's
// refracted rays land on the screen.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backdrop.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/environments.h"
#include "tests/render/render_test.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace refraction_cases
{
    namespace ref = shared_math_cases::reference;
    using D3 = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;
    using prep::BlendMode;
    using render_test::upload;

    inline constexpr float YFOV = 1.0f;
    inline constexpr float ZNEAR = 0.01f;
    inline constexpr uint32_t WIDTH = 64;
    inline constexpr uint32_t HEIGHT = 48;

    // The image without row padding.
    struct Pixels
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> rgba;

        [[nodiscard]] Pixel at(uint32_t x, uint32_t y) const
        {
            const size_t i = ((size_t{ y } * width) + x) * 4;
            return { rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3] };
        }
        bool operator==(const Pixels &) const = default;
    };

    inline Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    inline int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
    }

    // Fails unless every color channel's code is within `tolerance` of the linear value's code.
    inline void expect_codes(const Pixel &p, const D3 &linear, int tolerance, std::string_view what)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int want = code_of(linear.at(c));
            if (std::abs(static_cast<int>(p.at(c)) - want) > tolerance)
            {
                ASSERT_FAIL(
                    std::string(what) + ": channel " + std::to_string(c) + " is " + std::to_string(p.at(c)) +
                    ", want " + std::to_string(want) + " (" + std::to_string(linear.at(c)) + ")"
                );
            }
        }
    }

    // The eye at the origin looking down -Z over a solid background of sRGB `background`, without
    // tone mapping, so a pixel shows its display value clamped to 1.
    inline frame::FrameDesc frame_of(const D3 &background = { 0.0, 0.0, 0.0 })
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        const vec3 color{ static_cast<float>(background[0]), static_cast<float>(background[1]),
                          static_cast<float>(background[2]) };
        f.look.background_colors = { color, color };
        f.look.tone_mapper = frame::ToneMapper::None;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(YFOV, static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = WIDTH;
        v.render_height = HEIGHT;
        v.output_width = WIDTH;
        v.output_height = HEIGHT;
        return f;
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, 0).
    inline prep::PreparedMesh square(double z, double half = 10.0, double cx = 0.0)
    {
        const auto x0 = static_cast<float>(cx - half);
        const auto x1 = static_cast<float>(cx + half);
        const auto y = static_cast<float>(half);
        const auto depth = static_cast<float>(z);
        prep::PreparedPrimitive p;
        p.positions = { { x0, -y, depth }, { x1, -y, depth }, { x1, y, depth }, { x0, y, depth } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.vertex_count = 4;
        p.indices = { 0, 1, 2, 0, 2, 3 };
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // Unlit, so a fragment's color is its base color and the expected values need no lighting.
    inline prep::Material unlit(const D3 &color, double alpha = 1.0)
    {
        prep::Material m;
        m.unlit = true;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         static_cast<float>(alpha) };
        return m;
    }

    inline prep::Material glass(const D3 &color, double alpha, BlendMode mode)
    {
        prep::Material m = unlit(color, alpha);
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = mode;
        return m;
    }

    inline frame::DrawClass class_of(const prep::Material &m)
    {
        return m.alpha_class == prep::AlphaClass::Blend ? frame::DrawClass::Blend : frame::DrawClass::Opaque;
    }

    inline void add_draw(frame::FrameDesc &f, uint32_t mesh, uint32_t material, frame::DrawClass draw_class)
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.draw_class = draw_class;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        f.draws.push_back(draw);
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        f.instances.push_back(t);
        f.instance_nodes.push_back(0);
    }

    // Values whose halves are exact, so the nodes' storage adds no error.
    inline constexpr D3 OPAQUE_COLOR = { 0.25, 0.5, 0.75 };
    inline constexpr D3 BACKGROUND = { 0.5, 0.25, 0.75 };
    inline constexpr uint32_t CX = WIDTH / 2;
    inline constexpr uint32_t CY = HEIGHT / 2;

    using render_test::transmissive;

    // A dielectric with nothing but transmission, smooth or with `roughness`.
    inline prep::Material dielectric(const D3 &color, double roughness = 0.0)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         1.0f };
        m.metallic = 0.0f;
        m.roughness = static_cast<float>(roughness);
        return m;
    }

    inline D3 decoded(const Pixel &p)
    {
        return { ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0), ref::srgb_decode(p[2] / 255.0) };
    }

    inline constexpr double IOR = 1.5;
    inline constexpr D3 WHITE = { 1.0, 1.0, 1.0 };
    inline constexpr D3 NEAR_COLOR = { 0.75, 0.5, 0.25 };

    // `m`, made transmissive, with a volume of `thickness` behind its surface.
    inline prep::Material with_volume(
        const prep::Material &m,
        double thickness,
        prep::PreparedScene &scene,
        const std::array<float, 3> &attenuation_color = { 1.0f, 1.0f, 1.0f },
        double attenuation_distance = 0.0
    )
    {
        return render_test::with_volume(
            transmissive(m, 1.0, prep::AlphaClass::Opaque, scene),
            prep::VolumeParams{ .thickness = static_cast<float>(thickness),
                                .attenuation_distance = static_cast<float>(attenuation_distance),
                                .attenuation_color = attenuation_color },
            scene
        );
    }

    // An eye at the origin looking down -Z over a `width` x `height` render: a pinhole whose half
    // angles have tangents half_x and half_y, or an orthographic view half_x by half_y each way.
    struct Eye
    {
        bool ortho = false;
        double half_x = 0.0;
        double half_y = 0.0;
        uint32_t width = 0;
        uint32_t height = 0;

        // The origin and direction of the ray through render position (sx, sy), in pixels from
        // the top left corner.
        [[nodiscard]] std::array<D3, 2> ray(double sx, double sy) const
        {
            const double nx = (2.0 * sx / width) - 1.0;
            const double ny = 1.0 - (2.0 * sy / height);
            if (ortho)
            {
                return { D3{ nx * half_x, ny * half_y, 0.0 }, D3{ 0.0, 0.0, -1.0 } };
            }
            return { D3{ 0.0, 0.0, 0.0 }, D3{ nx * half_x, ny * half_y, -1.0 } };
        }

        // The render x position of point `p`.
        [[nodiscard]] double screen_x(const D3 &p) const
        {
            const double nx = ortho ? p[0] / half_x : p[0] / (-p[2] * half_x);
            return ((nx * 0.5) + 0.5) * width;
        }

        // The x at which the ray through render position (sx, sy) meets the plane z = `z`.
        [[nodiscard]] double x_at(double sx, double sy, double z) const
        {
            const auto [o, r] = ray(sx, sy);
            return o[0] + (r[0] * (z - o[2]) / r[2]);
        }
    };

    inline Eye perspective_eye(uint32_t n)
    {
        const double tan_half = std::tan(static_cast<double>(YFOV) / 2.0);
        return { false, tan_half * WIDTH / HEIGHT, tan_half, WIDTH * n, HEIGHT * n };
    }

    // The smooth glass plane through (0, 0, `z`) with unit normal `n`, `thickness` deep, as the
    // render pixel (x, y) sees it: the render x position of the backdrop it shows, which is where
    // its refracted ray leaves the volume, and the cosine of its view angle.
    struct Refracted
    {
        double sample_x = 0.0;
        double n_dot_v = 0.0;
    };

    inline Refracted refracted_at(const Eye &eye, double z, const D3 &n, double thickness, uint32_t x, uint32_t y)
    {
        const auto [o, r] = eye.ray(x + 0.5, y + 0.5);
        const double t = ((n[2] * (z - o[2])) - (n[0] * o[0]) - (n[1] * o[1])) / ref::dot(r, n);
        const D3 p = { o[0] + (r[0] * t), o[1] + (r[1] * t), o[2] + (r[2] * t) };
        const double length = std::sqrt(ref::dot(r, r));
        const D3 v = { -r[0] / length, -r[1] / length, -r[2] / length };
        const D3 d = ref::refraction_direction(n, v, IOR);
        const D3 exit = { p[0] + (d[0] * thickness), p[1] + (d[1] * thickness), p[2] + (d[2] * thickness) };
        return { eye.screen_x(exit), ref::dot(n, v) };
    }

    // The background weight of a white, smooth dielectric seen at `n_dot_v`.
    inline double remainder_at(const prep::PreparedImage &table, double n_dot_v)
    {
        const std::array<double, 2> t = render_test::table_at(table, n_dot_v, 0.03);
        const double f0 = ref::f0_from_ior(IOR);
        const double single = ref::fss_ess(f0, 0.03, n_dot_v, t[0], t[1]);
        return 1.0 - single - ref::fms_ems(f0, single, t[0], t[1]);
    }

    inline bool has_pass(const render::Backend &backend, std::string_view name)
    {
        const std::vector<render::PassTime> &passes = backend.stats().passes;
        return std::ranges::any_of(passes, [&](const render::PassTime &p) { return p.pass == name; });
    }

    // Whether `backend` ran pass `name`, as far as its last frame says. GPU frames name their passes
    // only through timestamps, which Apple's paravirtual GPU on CI's macOS runners lacks, so a frame
    // that names none passes this check (gpu_test::names_passes).
    inline bool ran(const render::Backend &backend, std::string_view name)
    {
        return backend.stats().passes.empty() || has_pass(backend, name);
    }

    // Opaque, unlit wall halves at z = `z` meeting at x = `split`: `left` and `right` colored.
    inline void add_wall(prep::PreparedScene &scene, double z, double split, const D3 &left, const D3 &right)
    {
        scene.meshes.push_back(square(z, (split + 40.0) / 2.0, (split - 40.0) / 2.0));
        scene.meshes.push_back(square(z, (40.0 - split) / 2.0, (split + 40.0) / 2.0));
        scene.materials.push_back(unlit(left));
        scene.materials.push_back(unlit(right));
    }

    inline void add_all(frame::FrameDesc &f, const prep::PreparedScene &scene)
    {
        for (uint32_t i = 0; i < scene.meshes.size(); ++i)
        {
            add_draw(f, i, i, class_of(scene.materials[i]));
        }
    }

    // Checks each output pixel of row CY whose render samples all show one wall half clear of the
    // split: its display value is the glass's own light, from `own`, plus each sample's weight
    // times the half its refracted ray shows. Returns the pixels whose half the refraction changed.
    inline uint32_t expect_refracted_row(
        const Pixels &image,
        const Pixels &own,
        uint32_t n,
        const std::function<Refracted(uint32_t, uint32_t)> &at,
        double split_x,
        const std::function<D3(double)> &weight,
        const D3 &left,
        const D3 &right
    )
    {
        uint32_t changed = 0;
        for (uint32_t ox = 0; ox < WIDTH; ++ox)
        {
            D3 sum = { 0.0, 0.0, 0.0 };
            bool clear = true;
            bool moved = false;
            for (uint32_t j = 0; j < n && clear; ++j)
            {
                for (uint32_t i = 0; i < n && clear; ++i)
                {
                    const uint32_t x = (ox * n) + i;
                    const uint32_t y = (CY * n) + j;
                    const Refracted r = at(x, y);
                    clear = std::abs(r.sample_x - split_x) > 1.5 && std::abs(x + 0.5 - split_x) > 1.5;
                    const bool on_left = r.sample_x < split_x;
                    moved = moved || on_left != (x + 0.5 < split_x);
                    const D3 w = weight(r.n_dot_v);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        sum.at(c) += w.at(c) * (on_left ? left : right).at(c) / (n * n);
                    }
                }
            }
            if (!clear)
            {
                continue;
            }
            const D3 base = decoded(own.at(ox, CY));
            const D3 want = { base[0] + sum[0], base[1] + sum[1], base[2] + sum[2] };
            expect_codes(image.at(ox, CY), want, 1, "refracted pixel " + std::to_string(ox));
            changed += moved ? 1 : 0;
        }
        return changed;
    }

    // A refracting slab, which splits light where `dispersion` is above 0, between blend layers over a
    // two-colored wall: three nodes per pixel, with the backdrop holding the layer behind the slab.
    inline prep::PreparedScene refracting_stack(double dispersion = 0.0)
    {
        prep::PreparedScene scene;
        add_wall(scene, -4.0, 0.5, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
        scene.meshes.push_back(square(-3.0));
        scene.materials.push_back(glass({ 1.0, 0.25, 0.25 }, 0.5, BlendMode::Blend));
        scene.meshes.push_back(square(-2.0));
        prep::Material slab = with_volume(dielectric({ 0.75, 1.0, 0.75 }, 0.6), 2.0, scene);
        if (dispersion > 0.0)
        {
            render_test::add_layer(
                slab, prep::Layer::Dispersion, prep::DispersionParams{ static_cast<float>(dispersion) }, scene
            );
            scene.transmission.dispersion = true;
        }
        scene.materials.push_back(slab);
        scene.meshes.push_back(square(-1.5));
        scene.materials.push_back(glass({ 0.25, 0.25, 1.0 }, 0.25, BlendMode::Blend));
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        // Rough enough for level 2 at this width.
        scene.transmission.max_blur = 0.6f;
        return scene;
    }

    inline frame::FrameDesc refracting_frame(const prep::PreparedScene &scene)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        return f;
    }

    // A volume's thickness is in mesh units, so a slab whose mesh and thickness shrink as its instance
    // grows refracts the same, also where the instance's squared scale would leave a float's range.
    inline void any_scale(render::Backend &backend)
    {
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const auto image_at = [&](float scale)
        {
            prep::PreparedScene scene;
            add_wall(scene, -4.0, 0.5, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
            scene.meshes.push_back(square(-2.0));
            for (vec3 &p : scene.meshes.back().primitives[0].positions)
            {
                p = p * (1.0f / scale);
            }
            const double thickness = 3.0 / static_cast<double>(scale);
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene, { 0.5f, 0.75f, 1.0f }, 6.0));
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            add_all(f, scene);
            f.instances.back().rows = { vec4{ scale, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, scale, 0.0f, 0.0f },
                                        vec4{ 0.0f, 0.0f, scale, 0.0f } };
            return pixels_of(backend.render(f));
        };
        const Pixels unscaled = image_at(1.0f);
        ASSERT_TRUE(ran(backend, "backdrop"));
        for (const float scale : { 1e-15f, 1e-8f, 1e10f, 1e15f })
        {
            const Pixels scaled = image_at(scale);
            ASSERT_TRUE(std::ranges::equal(
                scaled.rgba, unscaled.rgba, [](uint8_t p, uint8_t q) { return std::abs(int{ p } - int{ q }) <= 1; }
            ));
        }
    }

    // A smooth slab with a volume shows the backdrop where its refracted ray leaves, projected to the
    // screen. Off the axis the ray bends toward it, so pixels over one wall half show the other near
    // the split. The weight carries the volume's attenuation over the thickness, and a frame with the
    // wall black gives the glass's own light. Each supersample factor resolves the shifted samples.
    inline void shift(render::Backend &backend)
    {
        constexpr double thickness = 3.0;
        constexpr double distance = 6.0;
        const std::array<float, 3> attenuation = { 0.5f, 0.75f, 1.0f };
        const D3 left = { 0.25, 0.5, 0.75 };
        const D3 right = { 0.75, 0.5, 0.25 };
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        for (uint32_t n = 1; n <= 4; ++n)
        {
            const Eye eye = perspective_eye(n);
            // The split sits at 0.8 of the width, where the samples move inward by several pixels.
            const double split_x = 0.8 * eye.width;
            const double split = eye.x_at(split_x, eye.height / 2.0, -4.0);
            const auto scene_with = [&](const D3 &l, const D3 &r)
            {
                prep::PreparedScene scene;
                add_wall(scene, -4.0, split, l, r);
                scene.meshes.push_back(square(-2.0));
                scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene, attenuation, distance));
                scene.brdf_table = table;
                return scene;
            };
            const auto render_wall = [&](const D3 &l, const D3 &r)
            {
                const prep::PreparedScene scene = scene_with(l, r);
                upload(backend, scene);
                frame::FrameDesc f = frame_of(BACKGROUND);
                f.view.supersample = n;
                f.view.render_width = WIDTH * n;
                f.view.render_height = HEIGHT * n;
                add_all(f, scene);
                return pixels_of(backend.render(f));
            };
            const Pixels own = render_wall({ 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 });
            const Pixels image = render_wall(left, right);
            ASSERT_TRUE(ran(backend, "backdrop"));
            const auto weight = [&](double n_dot_v)
            {
                const double r = remainder_at(*table, n_dot_v);
                D3 w{};
                for (size_t c = 0; c < 3; ++c)
                {
                    w.at(c) = r * std::pow(static_cast<double>(attenuation.at(c)), thickness / distance);
                }
                return w;
            };
            const auto at = [&](uint32_t x, uint32_t y)
            { return refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, y); };
            const uint32_t changed = expect_refracted_row(image, own, n, at, split_x, weight, left, right);
            if (changed < 2)
            {
                ASSERT_FAIL(
                    "only " + std::to_string(changed) + " pixels changed halves at factor " + std::to_string(n)
                );
            }
        }
    }

    // In an orthographic view a slab refracts only where it tilts: the ray bends toward the slab's
    // normal, sideways on the screen by the same amount everywhere on it.
    inline void orthographic(render::Backend &backend)
    {
        constexpr double thickness = 3.0;
        constexpr double tilt = 0.5;
        constexpr double ymag = 2.0;
        const D3 left = { 0.25, 0.5, 0.75 };
        const D3 right = { 0.75, 0.5, 0.25 };
        const Eye eye{ true, ymag * WIDTH / HEIGHT, ymag, WIDTH, HEIGHT };
        const D3 normal = { std::sin(tilt), 0.0, std::cos(tilt) };
        const double split_x = 0.5 * WIDTH;
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const auto render_wall = [&](const D3 &l, const D3 &r)
        {
            prep::PreparedScene scene;
            add_wall(scene, -8.0, 0.0, l, r);
            scene.meshes.push_back(square(0.0, 4.0));
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            frame::View &v = f.view;
            v.projection =
                orthographic_reverse_z(static_cast<float>(ymag), static_cast<float>(WIDTH) / HEIGHT, 0.1f, 100.0f);
            v.projection_kind = scene::Projection::Orthographic;
            const std::optional<mat4> inverse_projection = inverse(v.projection);
            ASSERT_TRUE(inverse_projection.has_value());
            v.inverse_projection = *inverse_projection;
            v.znear = 0.1f;
            f.scene_diameter = 16.0f;
            add_all(f, scene);
            const auto c = static_cast<float>(std::cos(tilt));
            const auto s = static_cast<float>(std::sin(tilt));
            f.instances.back().rows = { vec4{ c, 0.0f, s, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                                        vec4{ -s, 0.0f, c, -2.0f } };
            return pixels_of(backend.render(f));
        };
        const Pixels own = render_wall({ 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 });
        const Pixels image = render_wall(left, right);
        const auto weight = [&](double n_dot_v)
        {
            const double r = remainder_at(*table, n_dot_v);
            return D3{ r, r, r };
        };
        const auto at = [&](uint32_t x, uint32_t y) { return refracted_at(eye, -2.0, normal, thickness, x, y); };
        const uint32_t changed = expect_refracted_row(image, own, 1, at, split_x, weight, left, right);
        ASSERT_TRUE(changed >= 2);
    }

    // Content of the backdrop in front of the refracting node does not show through it at an offset:
    // where a pixel's refracted ray lands on an opaque quad nearer than the glass, the pixel shows the
    // wall behind it instead.
    inline void depth_guard(render::Backend &backend)
    {
        constexpr double thickness = 3.0;
        const Eye eye = perspective_eye(1);
        // The near quad covers the screen left of `edge_x`, past which pixels shift onto it.
        const double edge_x = 0.8 * WIDTH;
        const double edge = eye.x_at(edge_x, HEIGHT / 2.0, -1.0);
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const auto render_wall = [&](const D3 &wall)
        {
            prep::PreparedScene scene;
            scene.meshes.push_back(square(-4.0));
            scene.materials.push_back(unlit(wall));
            scene.meshes.push_back(square(-1.0, (edge + 40.0) / 2.0, (edge - 40.0) / 2.0));
            scene.materials.push_back(unlit(NEAR_COLOR));
            scene.meshes.push_back(square(-2.0));
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            add_all(f, scene);
            return pixels_of(backend.render(f));
        };
        const D3 wall = { 0.25, 0.5, 0.75 };
        const Pixels own = render_wall({ 0.0, 0.0, 0.0 });
        const Pixels image = render_wall(wall);
        uint32_t guarded = 0;
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const Refracted r = refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, CY);
            if (x + 0.5 < edge_x + 1.5 || r.sample_x > edge_x - 1.5)
            {
                continue;
            }
            const double w = remainder_at(*table, r.n_dot_v);
            const D3 base = decoded(own.at(x, CY));
            expect_codes(
                image.at(x, CY), { base[0] + (w * wall[0]), base[1] + (w * wall[1]), base[2] + (w * wall[2]) }, 1,
                "guarded pixel " + std::to_string(x)
            );
            ++guarded;
        }
        ASSERT_TRUE(guarded >= 2);
    }

    // Masked glass below its cutoff leaves nothing behind, not even a depth for the guard to test:
    // a slab's refracted rays that land behind it show the wall as they do without it.
    inline void masked_out_glass(render::Backend &backend)
    {
        constexpr double thickness = 3.0;
        const Eye eye = perspective_eye(1);
        // The slab covers the screen right of `edge_x`, the masked glass the rest, nearer.
        constexpr double edge_x = 52.0;
        uint32_t under = 0;
        for (uint32_t x = static_cast<uint32_t>(edge_x) + 1; x < WIDTH; ++x)
        {
            under += refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, CY).sample_x < edge_x - 1.0 ? 1U : 0U;
        }
        ASSERT_TRUE(under >= 2);
        platform::ThreadPool pool(1);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const auto render_with = [&](bool masked)
        {
            prep::PreparedScene scene;
            add_wall(scene, -8.0, eye.x_at(50.0, HEIGHT / 2.0, -8.0), { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
            const double slab = eye.x_at(edge_x, HEIGHT / 2.0, -2.0);
            scene.meshes.push_back(square(-2.0, (40.0 - slab) / 2.0, (slab + 40.0) / 2.0));
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
            if (masked)
            {
                const double cut_edge = eye.x_at(edge_x, HEIGHT / 2.0, -1.0);
                scene.meshes.push_back(square(-1.0, (cut_edge + 40.0) / 2.0, (cut_edge - 40.0) / 2.0));
                prep::Material cut = dielectric(WHITE);
                cut.base_color.w = 0.25f;
                cut.alpha_cutoff = 0.5f;
                scene.materials.push_back(transmissive(cut, 1.0f, prep::AlphaClass::Mask, scene));
            }
            scene.brdf_table = table;
            upload(backend, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            add_all(f, scene);
            return pixels_of(backend.render(f));
        };
        ASSERT_TRUE(render_with(true) == render_with(false));
    }

    // With nothing behind the glass, the backdrop is the background alone, so a refracting slab shows
    // what the same glass without a volume does at the mirrored pixel. Environment backgrounds enter
    // the backdrop exposed and scaled, the others join through the transmittance.
    inline void backgrounds(render::Backend &backend)
    {
        platform::ThreadPool pool(1);
        prep::PreparedScene scene;
        scene.meshes = { square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
        scene.materials.push_back(with_volume(dielectric({ 1.0, 0.75, 0.5 }), 1.0, scene));
        scene.materials.push_back(transmissive(dielectric({ 1.0, 0.75, 0.5 }), 1.0, prep::AlphaClass::Opaque, scene));
        scene.brdf_table = prep::brdf_table(&pool);
        scene.environments.push_back(render_test::uniform_environment(0.5f, pool));
        upload(backend, scene);
        const std::array<frame::Background, 4> backgrounds = { frame::Background::Color, frame::Background::Gradient,
                                                               frame::Background::Environment,
                                                               frame::Background::Color };
        for (size_t b = 0; b < backgrounds.size(); ++b)
        {
            frame::FrameDesc f = frame_of(BACKGROUND);
            f.look.background = backgrounds.at(b);
            f.look.background_colors = { vec3{ 0.25f, 0.5f, 0.75f }, vec3{ 0.75f, 0.5f, 0.25f } };
            f.look.transparent_background = b == 3;
            f.look.exposure = 1.0f;
            add_all(f, scene);
            const Pixels image = pixels_of(backend.render(f));
            ASSERT_TRUE(ran(backend, "backdrop"));
            for (const uint32_t y : { 2U, CY, HEIGHT - 3 })
            {
                for (const uint32_t x : { 4U, CX / 2 })
                {
                    const Pixel volume = image.at(x, y);
                    const Pixel thin = image.at(WIDTH - 1 - x, y);
                    for (size_t c = 0; c < 4; ++c)
                    {
                        if (std::abs(static_cast<int>(volume.at(c)) - static_cast<int>(thin.at(c))) > 1)
                        {
                            ASSERT_FAIL(
                                "background " + std::to_string(b) + " at " + std::to_string(x) + "," +
                                std::to_string(y) + " channel " + std::to_string(c) + ": " +
                                std::to_string(volume.at(c)) + " against " + std::to_string(thin.at(c))
                            );
                        }
                    }
                }
            }
        }
    }

    // An environment background enters the backdrop and refracts with the rest: with the sky split
    // where the wall was, pixels near the split show its other side. Reflections off the slab look
    // behind the eye, where the sky is all dark, so a frame under a dark sky gives the glass's own
    // light plus the dark sky it lets through.
    inline void environment(render::Backend &backend)
    {
        constexpr double thickness = 3.0;
        constexpr D3 dark = { 0.25, 0.25, 0.25 };
        constexpr D3 bright = { 0.75, 0.5, 1.0 };
        const Eye eye = perspective_eye(1);
        const double split_x = 0.8 * WIDTH;
        // The tangent of the split's angle from the view axis.
        const double split = ((2.0 * split_x / WIDTH) - 1.0) * eye.half_x;
        platform::ThreadPool pool(4);
        const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
        const auto render_under = [&](const prep::Environment &sky)
        {
            prep::PreparedScene scene;
            scene.meshes.push_back(square(-2.0));
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
            scene.brdf_table = table;
            scene.environments.push_back(sky);
            upload(backend, scene);
            frame::FrameDesc f = frame_of();
            f.look.background = frame::Background::Environment;
            add_all(f, scene);
            return pixels_of(backend.render(f));
        };
        // Prepared once for both backends, and wide enough that the background blends across the split
        // over a fraction of a pixel.
        static const prep::Environment dark_sky =
            render_test::environment_of([&](const D3 &) { return dark; }, pool, 512);
        static const prep::Environment split_sky = render_test::environment_of(
            [&](const D3 &d) { return d[2] < 0.0 && d[0] > -d[2] * split ? bright : dark; }, pool, 512
        );
        const Pixels own = render_under(dark_sky);
        const Pixels image = render_under(split_sky);
        const auto weight = [&](double n_dot_v)
        {
            const double r = remainder_at(*table, n_dot_v);
            return D3{ r, r, r };
        };
        const auto at = [&](uint32_t x, uint32_t y)
        { return refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, y); };
        const D3 lift = { bright[0] - dark[0], bright[1] - dark[1], bright[2] - dark[2] };
        const uint32_t changed = expect_refracted_row(image, own, 1, at, split_x, weight, { 0.0, 0.0, 0.0 }, lift);
        ASSERT_TRUE(changed >= 2);
    }

    // The backdrop holds the background at the level the composite shows it at. The glass is thick
    // enough to shift every pixel but those near the center, which show the background without the
    // backdrop, and the black sky behind the eye leaves nothing to reflect.
    inline void minified_environment(render::Backend &backend)
    {
        constexpr uint32_t width = 1024;
        constexpr double thickness = 0.5;
        const Eye eye = perspective_eye(1);
        platform::ThreadPool pool(4);
        prep::PreparedScene scene;
        scene.meshes.push_back(square(-2.0));
        scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
        scene.brdf_table = prep::brdf_table(&pool);
        // Prepared once for both backends, with a period of 8 texels, so the levels around the one shown
        // differ in contrast.
        static const prep::Environment waves = render_test::environment_of(
            [](const D3 &d)
            {
                const double wave = std::sin(130.0 * d[0]) * std::sin(130.0 * d[1]);
                return d[2] < 0.0 ? D3{ 0.5 + (0.4 * wave), 0.5 - (0.4 * wave), 0.5 } : D3{};
            },
            pool, width
        );
        scene.environments.push_back(waves);
        upload(backend, scene);
        frame::FrameDesc f = frame_of();
        f.look.background = frame::Background::Environment;
        add_all(f, scene);
        const Pixels image = pixels_of(backend.render(f));
        ASSERT_TRUE(ran(backend, "backdrop"));

        // A pixel at the center covers 2 tan(YFOV / 2) / HEIGHT radians squared, and one along a ray
        // of length r covers r^3 less.
        const double center = std::log2(2.0 * eye.half_y / HEIGHT * (width / 2.0) / std::numbers::pi) - 0.5;
        ASSERT_TRUE(center > 1.0);
        std::vector<D3> backdrop;
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            for (uint32_t x = 0; x < WIDTH; ++x)
            {
                const D3 ray = eye.ray(x + 0.5, y + 0.5)[1];
                const double length = std::sqrt(ref::dot(ray, ray));
                backdrop.push_back(render_test::panorama_at(
                    scene.environments[0].background, { ray[0] / length, ray[1] / length, ray[2] / length },
                    center - (1.5 * std::log2(length))
                ));
            }
        }
        const D3 normal = { 0.0, 0.0, 1.0 };
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            for (uint32_t x = 0; x < WIDTH; ++x)
            {
                const D3 ray = eye.ray(x + 0.5, y + 0.5)[1];
                const double length = std::sqrt(ref::dot(ray, ray));
                const D3 d =
                    ref::refraction_direction(normal, { -ray[0] / length, -ray[1] / length, -ray[2] / length }, IOR);
                const D3 exit = { (2.0 * ray[0]) + (d[0] * thickness), (2.0 * ray[1]) + (d[1] * thickness),
                                  -2.0 + (d[2] * thickness) };
                double qx = eye.screen_x(exit) - 0.5;
                double qy = ((0.5 - (0.5 * exit[1] / (-exit[2] * eye.half_y))) * HEIGHT) - 0.5;
                // Glass that shifts less shows the background straight through.
                if (std::max(std::abs(qx - x), std::abs(qy - y)) < 1.0 / 16.0)
                {
                    qx = x;
                    qy = y;
                }
                const auto x0 = static_cast<uint32_t>(std::clamp(qx, 0.0, WIDTH - 2.0));
                const auto y0 = static_cast<uint32_t>(std::clamp(qy, 0.0, HEIGHT - 2.0));
                const double fx = std::clamp(qx - x0, 0.0, 1.0);
                const double fy = std::clamp(qy - y0, 0.0, 1.0);
                const double weight = remainder_at(*scene.brdf_table, 1.0 / length);
                D3 want{};
                for (size_t c = 0; c < 3; ++c)
                {
                    const auto at = [&](uint32_t i, uint32_t j)
                    { return backdrop[(size_t{ y0 + j } * WIDTH) + x0 + i].at(c); };
                    const double top = at(0, 0) + ((at(1, 0) - at(0, 0)) * fx);
                    const double bottom = at(0, 1) + ((at(1, 1) - at(0, 1)) * fx);
                    want.at(c) = weight * (top + ((bottom - top) * fy));
                }
                expect_codes(image.at(x, y), want, 3, std::to_string(x) + "," + std::to_string(y));
            }
        }
    }

    // Blur alone refracts from the smallest code whose level reaches BACKDROP_MIN_LOD: one code below
    // it, the scene builds no backdrop.
    inline void blur_threshold(render::Backend &backend)
    {
        platform::ThreadPool pool(1);
        const uint32_t r_min =
            render::backdrop_r_min(render::backdrop_width_scale(WIDTH), render::backdrop_chain_top(WIDTH, HEIGHT));
        ASSERT_TRUE(r_min < 256U);
        for (const uint32_t code : { r_min - 1, r_min })
        {
            const double roughness = code / 255.0;
            prep::PreparedScene scene;
            scene.meshes = { square(-2.0) };
            scene.materials.push_back(transmissive(dielectric(WHITE, roughness), 1.0, prep::AlphaClass::Opaque, scene));
            scene.transmission.max_blur = static_cast<float>(roughness);
            scene.brdf_table = prep::brdf_table(&pool);
            upload(backend, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            add_all(f, scene);
            static_cast<void>(backend.render(f));
            if (code == r_min)
            {
                ASSERT_TRUE(ran(backend, "backdrop"));
            }
            else
            {
                ASSERT_FALSE(has_pass(backend, "backdrop"));
            }
        }
    }
} // namespace refraction_cases
