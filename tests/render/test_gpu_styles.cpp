#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/shading.h"
#include "src/render/image.h"
#include "src/render/styles.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"

#include "rasterminal_tests_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The host references need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    namespace ref = shared_math_cases::reference;
    using D3 = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;
    using Texel8 = std::array<uint8_t, 4>;

    constexpr double PI = std::numbers::pi;
    constexpr float ZNEAR = 0.01f;

    D3 widen(const vec3 &v)
    {
        return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
    }

    vec3 narrow(const D3 &v)
    {
        return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
    }

    D3 times(const D3 &a, const D3 &b)
    {
        return { a[0] * b[0], a[1] * b[1], a[2] * b[2] };
    }

    D3 mix(const D3 &a, const D3 &b, double t)
    {
        return { a[0] + ((b[0] - a[0]) * t), a[1] + ((b[1] - a[1]) * t), a[2] + ((b[2] - a[2]) * t) };
    }

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // The eye at the origin looking down -Z over a black background, without tone mapping, so a
    // pixel shows its radiance clamped to 1. Orthographic views are `half` units tall each way.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, std::optional<float> half = std::nullopt)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection =
            half ? orthographic_reverse_z(*half, aspect, ZNEAR, 100.0f) : perspective_reverse_z(1.0f, aspect, ZNEAR);
        v.projection_kind = half ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = width;
        v.render_height = height;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    // Draws mesh `mesh` with `material` as one instance of scene node `node`, moved by `offset`.
    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        frame::DrawClass draw_class = frame::DrawClass::Opaque,
        uint32_t node = 0,
        const vec3 &offset = {}
    )
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, offset.x }, vec4{ 0.0f, 1.0f, 0.0f, offset.y },
                   vec4{ 0.0f, 0.0f, 1.0f, offset.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.cull_back = true;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
        f.instances.push_back(t);
        f.instance_nodes.push_back(node);
    }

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
    };

    Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        p.rgba.reserve(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
    }

    bool black(const Pixel &p)
    {
        return p[0] == 0 && p[1] == 0 && p[2] == 0;
    }

    // Fails unless every channel's code is within `tolerance` of the linear value's code.
    void expect_codes(const Pixel &p, const D3 &linear, int tolerance, std::string_view what)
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

    // The passes the backend's last frame ran, by name.
    bool ran(const render::Backend &backend, std::string_view pass)
    {
        return std::ranges::any_of(
            backend.stats().passes, [pass](const render::PassTime &p) { return std::string_view(p.pass) == pass; }
        );
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, cy), with UVs from
    // (0, 0) at its bottom left to (1, 1) at its top right.
    prep::PreparedMesh square(double z, double half, double cx = 0.0, double cy = 0.0)
    {
        prep::PreparedPrimitive p;
        const auto corner = [&](double x, double y) { return narrow({ cx + x, cy + y, z }); };
        p.positions = { corner(-half, -half), corner(half, -half), corner(half, half), corner(-half, half) };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // A UV sphere wound counterclockwise seen from outside, without the degenerate pole triangles.
    // Its vertex at (0, 0, radius) from the center has the normal +Z.
    prep::PreparedMesh sphere(const D3 &center, double radius, uint32_t stacks, uint32_t slices)
    {
        prep::PreparedPrimitive p;
        for (uint32_t i = 0; i <= stacks; ++i)
        {
            const double theta = PI * i / stacks;
            for (uint32_t j = 0; j <= slices; ++j)
            {
                const double phi = 2.0 * PI * j / slices;
                const D3 n = { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                p.normals.push_back(narrow(n));
                p.positions.push_back(narrow({ center[0] + (n[0] * radius), center[1] + (n[1] * radius),
                                               center[2] + (n[2] * radius) }));
            }
        }
        const auto vertex = [slices](uint32_t i, uint32_t j) { return (i * (slices + 1)) + j; };
        const auto emit = [&](uint32_t a, uint32_t b, uint32_t c)
        {
            const vec3 n = cross(p.positions[b] - p.positions[a], p.positions[c] - p.positions[a]);
            if (dot(n, n) < 1e-12f)
            {
                return;
            }
            if (dot(n, p.normals[a]) < 0.0f)
            {
                std::swap(b, c);
            }
            p.indices.insert(p.indices.end(), { a, b, c });
        };
        for (uint32_t i = 0; i < stacks; ++i)
        {
            for (uint32_t j = 0; j < slices; ++j)
            {
                emit(vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1));
                emit(vertex(i, j), vertex(i + 1, j + 1), vertex(i, j + 1));
            }
        }
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    prep::Material lit_material(const D3 &base_color, double roughness = 0.5)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(base_color[0]), static_cast<float>(base_color[1]),
                         static_cast<float>(base_color[2]), 1.0f };
        m.metallic = 0.0f;
        m.roughness = static_cast<float>(roughness);
        return m;
    }

    // An RGBA8 image of one level, read as sRGB, linear or both, texel (x, y) from `texel` with
    // row 0 at the top.
    prep::PreparedImage rgba8_image(
        uint32_t width, uint32_t height, bool srgb, bool linear, const std::function<Texel8(uint32_t, uint32_t)> &texel
    )
    {
        prep::PreparedImage image;
        image.srgb = srgb;
        image.linear = linear;
        image.levels.push_back({ width, height, 0 });
        image.texels.resize((size_t{ width } * height * 4) + prep::RGBA8_TAIL_BYTES);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const Texel8 t = texel(x, y);
                std::memcpy(image.texels.data() + (((size_t{ y } * width) + x) * 4), t.data(), 4);
            }
        }
        return image;
    }

    prep::PreparedImage constant_image(const Texel8 &texel, bool srgb, bool linear)
    {
        return rgba8_image(1, 1, srgb, linear, [&](uint32_t, uint32_t) { return texel; });
    }

    // A 16 by 16 image whose alpha cuts a round hole of radius 0.25 in uv about (0.5, 0.5).
    prep::PreparedImage holed_image()
    {
        return rgba8_image(
            16, 16, true, true,
            [](uint32_t x, uint32_t y)
            {
                const bool hole = std::hypot(((x + 0.5) / 16.0) - 0.5, ((y + 0.5) / 16.0) - 0.5) < 0.25;
                return Texel8{ 200, 120, 40, static_cast<uint8_t>(hole ? 0 : 255) };
            }
        );
    }

    constexpr prep::Sampler NEAREST_CLAMP = { .mag = prep::Filter::Nearest,
                                              .min = prep::Filter::Nearest,
                                              .mip = prep::Filter::Nearest,
                                              .wrap_u = prep::Wrap::ClampToEdge,
                                              .wrap_v = prep::Wrap::ClampToEdge,
                                              .anisotropy = 1.0f };

    double decoded(uint8_t code)
    {
        return ref::srgb_decode(code / 255.0);
    }

    D3 srgb_unorm(const Texel8 &code)
    {
        return { decoded(code[0]), decoded(code[1]), decoded(code[2]) };
    }

    frame::Light directional(const D3 &travel, double radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        const double norm = std::sqrt((travel[0] * travel[0]) + (travel[1] * travel[1]) + (travel[2] * travel[2]));
        l.direction = narrow({ travel[0] / norm, travel[1] / norm, travel[2] / norm });
        const auto r = static_cast<float>(radiance);
        l.radiance = { r, r, r };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    frame::Light ambient(float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Ambient;
        l.radiance = { radiance, radiance, radiance };
        return l;
    }

    // An environment of uniform radiance `radiance`.
    prep::Environment uniform_environment(float radiance, platform::ThreadPool &pool)
    {
        constexpr uint32_t width = 64;
        constexpr uint32_t height = 32;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        image.levels.push_back({ width, height, std::vector<uint8_t>(size_t{ width } * height * 16) });
        const std::array<float, 4> texel = { radiance, radiance, radiance, 1.0f };
        for (size_t i = 0; i < size_t{ width } * height; ++i)
        {
            std::memcpy(image.levels[0].pixels.data() + (i * 16), texel.data(), 16);
        }
        platform::Expected<prep::Environment, std::string> prepared = prep::prepare_environment(image, &pool, nullptr);
        if (!prepared)
        {
            ASSERT_FAIL(prepared.error());
        }
        return std::move(*prepared);
    }

    prep::WorldBounds bounds_of(const D3 &lo, const D3 &hi)
    {
        prep::WorldBounds b;
        b.min = { lo[0], lo[1], lo[2] };
        b.max = { hi[0], hi[1], hi[2] };
        b.center = (b.min + b.max) * 0.5;
        b.radius = length(b.max - b.min) * 0.5;
        return b;
    }

    // Gives directional light `light` its map over `bounds`, whose center is the shadow anchor. The
    // world is the camera space of frame_of, so the eye is at the origin.
    void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const dvec3 travel = { static_cast<double>(l.direction.x), static_cast<double>(l.direction.y),
                               static_cast<double>(l.direction.z) };
        frame::ShadowMap map = frame::fit_shadow_map({ frame::LightType::Directional, {}, travel, 0.0 }, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
        f.shadow_anchor = bounds.center;
        const dvec3 offset = -bounds.center;
        f.eye_from_anchor = { static_cast<float>(offset.x), static_cast<float>(offset.y),
                              static_cast<float>(offset.z) };
    }

    // studio_terms of shared/styles.slang in double, for unit normal `n` and view vector `v` under
    // the frame's rig, with ambient visibility 1.
    std::array<double, 2> studio_of(const frame::View &view, const D3 &n, const D3 &v)
    {
        const render::StudioRig rig = render::studio_rig(view);
        std::array<double, render::cpu::SHARED_INPUTS> x{};
        const std::array<D3, 6> inputs = { n, v, widen(rig.key), widen(rig.fill), widen(rig.rim), widen(rig.up) };
        for (size_t k = 0; k < inputs.size(); ++k)
        {
            std::ranges::copy(inputs.at(k), x.begin() + static_cast<ptrdiff_t>(k * 3));
        }
        x[18] = 1.0;
        const shared_math_cases::DColor t = ref::studio_terms(x);
        return { t[0], t[1] };
    }

    D3 solid_of(const D3 &albedo, const std::array<double, 2> &t)
    {
        return { (albedo[0] * t[0]) + t[1], (albedo[1] * t[0]) + t[1], (albedo[2] * t[0]) + t[1] };
    }

    // The matcap's texel (i, j) as the double formula gives it, x weighing the albedo and y the
    // specular radiance.
    std::array<double, 2> matcap_formula(uint32_t i, uint32_t j)
    {
        constexpr double size = render::MATCAP_SIZE;
        const shared_math_cases::DColor n = ref::matcap_normal((i + 0.5) / size, (j + 0.5) / size);
        std::array<double, render::cpu::SHARED_INPUTS> x{};
        const std::array<D3, 6> inputs = { D3{ n[0], n[1], n[2] },    D3{ 0.0, 0.0, 1.0 },
                                           widen(render::STUDIO_KEY), widen(render::STUDIO_FILL),
                                           widen(render::STUDIO_RIM), D3{ 0.0, 1.0, 0.0 } };
        for (size_t k = 0; k < inputs.size(); ++k)
        {
            std::ranges::copy(inputs.at(k), x.begin() + static_cast<ptrdiff_t>(k * 3));
        }
        x[18] = 1.0;
        const shared_math_cases::DColor t = ref::studio_terms(x);
        return { t[0], t[1] };
    }

    double half_rounded(double v)
    {
        return static_cast<double>(prep::half_to_float(prep::float_to_half(static_cast<float>(v))));
    }

    // The scene of the Solid tests: a square facing the eye with a base color texture and vertex
    // colors, so a Solid color that took either would show it.
    prep::PreparedScene textured_square_scene(const D3 &factor)
    {
        prep::PreparedScene scene;
        prep::PreparedMesh mesh = square(-3.0, 10.0);
        mesh.primitives[0].colors.assign(4, prep::Color16{ 52428, 39321, 65535, 65535 });
        scene.meshes.push_back(std::move(mesh));
        scene.images.push_back(constant_image({ 180, 120, 60, 255 }, true, false));
        scene.samplers.push_back(NEAREST_CLAMP);
        scene.textures = { { 0, 0 } };
        prep::Material m = lit_material(factor);
        m.base_color_texture.texture = 0;
        scene.materials.push_back(m);
        return scene;
    }

    frame::FrameDesc solid_frame(uint32_t width, uint32_t height, frame::SolidColor color)
    {
        frame::FrameDesc f = frame_of(width, height, 1.0f);
        f.look.style = frame::Style::Solid;
        f.look.solid_color = color;
        return f;
    }
} // namespace

// Under the studio rig a surface facing the eye of an orthographic view shows SOLID_NEUTRAL times
// the albedo weight plus the specular term of the double formula.
TEST(gpu_styles, solid_studio_value)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, textured_square_scene({ 0.9, 0.2, 0.1 }));
    frame::FrameDesc f = solid_frame(16, 12, frame::SolidColor::Neutral);
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 want = solid_of(widen(render::SOLID_NEUTRAL), studio_of(f.view, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 }));
    expect_codes(image.at(8, 6), want, 1, "studio");
}

// The Solid style takes no scene light, environment or shadow: adding all three changes no byte.
TEST(gpu_styles, solid_ignores_lighting)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(4);
    prep::PreparedScene scene = textured_square_scene({ 0.9, 0.2, 0.1 });
    scene.meshes.push_back(square(-2.0, 0.5));
    scene.environments.push_back(uniform_environment(3.0f, pool));
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    for (const frame::SolidLighting lighting : { frame::SolidLighting::Studio, frame::SolidLighting::Matcap })
    {
        frame::FrameDesc f = solid_frame(32, 24, frame::SolidColor::Material);
        f.look.solid_lighting = lighting;
        add_draw(f, 0, 0);
        add_draw(f, 1, 0);
        const Pixels plain = pixels_of(gpu.render(f));
        f.look.environment = 0;
        f.look.shadows = true;
        f.lights = { directional({ 0.3, -0.2, -1.0 }, 20.0), ambient(2.0f) };
        add_map(f, 0, bounds_of({ -10.0, -10.0, -3.0 }, { 10.0, 10.0, -2.0 }));
        const Pixels lit = pixels_of(gpu.render(f));
        ASSERT_TRUE(plain.rgba == lit.rgba);
    }
}

// The Material color is the base color factor alone: the texture and vertex colors change nothing.
TEST(gpu_styles, solid_material_color)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    const D3 factor = { 0.9, 0.5, 0.2 };
    upload(gpu, textured_square_scene(factor));
    frame::FrameDesc f = solid_frame(16, 12, frame::SolidColor::Material);
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 want = solid_of(factor, studio_of(f.view, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 }));
    for (uint32_t y = 0; y < image.height; ++y)
    {
        for (uint32_t x = 0; x < image.width; ++x)
        {
            ASSERT_TRUE(image.at(x, y) == image.at(0, 0));
        }
    }
    expect_codes(image.at(0, 0), want, 1, "material");
}

// Two instances of one mesh in different nodes take their nodes' random colors, the same on the
// next frame. The backend keeps the colors while the nodes stay, so swapping them must swap the
// colors.
TEST(gpu_styles, solid_random_color)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(square(-3.0, 0.4));
    scene.materials.push_back(lit_material({ 0.5, 0.5, 0.5 }));
    upload(gpu, scene);
    frame::FrameDesc f = solid_frame(32, 16, frame::SolidColor::Random);
    constexpr std::array<uint32_t, 2> nodes = { 3, 7 };
    add_draw(f, 0, 0, frame::DrawClass::Opaque, nodes[0], { -1.0f, 0.0f, 0.0f });
    add_draw(f, 0, 0, frame::DrawClass::Opaque, nodes[1], { 1.0f, 0.0f, 0.0f });
    const Pixels image = pixels_of(gpu.render(f));
    const std::array<double, 2> t = studio_of(f.view, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 });
    expect_codes(image.at(8, 8), solid_of(widen(render::node_color(nodes[0])), t), 1, "first node");
    expect_codes(image.at(24, 8), solid_of(widen(render::node_color(nodes[1])), t), 1, "second node");
    ASSERT_TRUE(image.at(8, 8) != image.at(24, 8));
    const Pixels again = pixels_of(gpu.render(f));
    ASSERT_TRUE(again.rgba == image.rgba);
    std::swap(f.instance_nodes[0], f.instance_nodes[1]);
    const Pixels swapped = pixels_of(gpu.render(f));
    ASSERT_TRUE(swapped.at(8, 8) == image.at(24, 8));
    ASSERT_TRUE(swapped.at(24, 8) == image.at(8, 8));
}

// The matcap shader's image: every texel against the double formula within the half float rounding
// of its value, which includes the texels outside the disc, whose normal is their rim point's.
TEST(gpu_styles, matcap_image)
{
    namespace gpu = render::gpu;
    const gpu_test::Gpu device;
    constexpr uint32_t size = render::MATCAP_SIZE;
    const gpu::TextureHandle image = device->create_texture({ .format = gpu::Format::RG16Float,
                                                              .width = size,
                                                              .height = size,
                                                              .usage = { .storage = true, .transfer_src = true },
                                                              .name = "matcap" });
    const gpu::BufferHandle readback = device->create_buffer(
        { .size = uint64_t{ size } * size * 4, .usage = { .readback = true }, .name = "matcap readback" }
    );
    device->bind_storage_image(gpu::MATCAP_BINDING, image, 0);
    struct Push
    {
        std::array<float, 4> key;
        std::array<float, 4> fill;
        std::array<float, 4> rim;
        std::array<uint32_t, 4> size;
    };
    const auto padded = [](const vec3 &v) { return std::array<float, 4>{ v.x, v.y, v.z, 0.0f }; };
    const Push push{
        padded(render::STUDIO_KEY), padded(render::STUDIO_FILL), padded(render::STUDIO_RIM), { size, 0, 0, 0 }
    };
    const gpu::PipelineHandle pipeline = device->create_pipeline(gpu::ComputePipelineDesc{
        .shader = test_shaders::matcap_fill, .push_constant_bytes = sizeof(Push), .name = "matcap" });
    const std::array<gpu::Pass, 3> passes = {
        gpu::Pass{ .name = "matcap",
                   .accesses = { { .texture = image, .usage = gpu::Usage::StorageWrite } },
                   .record =
                       [&](gpu::Commands &c)
                   {
                       c.bind(pipeline);
                       c.push_constants(std::as_bytes(std::span(&push, 1)));
                       c.dispatch(size / 8, size / 8, 1);
                   } },
        gpu::Pass{ .name = "copy",
                   .accesses = { { .texture = image, .usage = gpu::Usage::TransferSrc },
                                 { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                   .record = [&](gpu::Commands &c) { c.copy_texture_to_buffer(image, 0, readback, 0); } },
        gpu::Pass{ .name = "read", .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } },
    };
    ASSERT_TRUE(device->execute(passes));
    device.expect_clean();
    const std::span<const std::byte> texels = device->mapped(readback);
    size_t outside = 0;
    for (uint32_t j = 0; j < size; ++j)
    {
        for (uint32_t i = 0; i < size; ++i)
        {
            const std::array<double, 2> want = matcap_formula(i, j);
            const double x = ((i + 0.5) * 2.0 / size) - 1.0;
            const double y = 1.0 - ((j + 0.5) * 2.0 / size);
            outside += (x * x) + (y * y) > 1.0 ? 1U : 0U;
            for (size_t c = 0; c < 2; ++c)
            {
                uint16_t bits = 0;
                std::memcpy(&bits, texels.data() + (((((size_t{ j } * size) + i) * 2) + c) * 2), sizeof(bits));
                const auto got = static_cast<double>(prep::half_to_float(bits));
                const double w = want.at(c);
                // One step of the half float at the value: the float32 evaluation may round the
                // other way at a tie.
                const double step = w > 0.0 ? std::max(std::exp2(std::floor(std::log2(w)) - 10.0), 0x1p-24) : 0x1p-24;
                if (!(std::abs(got - w) <= step))
                {
                    ASSERT_FAIL(
                        "texel " + std::to_string(i) + "," + std::to_string(j) + " channel " + std::to_string(c) +
                        " is " + std::to_string(got) + ", want " + std::to_string(w)
                    );
                }
            }
        }
    }
    ASSERT_TRUE(outside > size * size / 5);
    device->destroy(image);
    device->destroy(readback);
}

// A sphere at the center of an orthographic view under the matcap: the center pixel shows the
// bilinear read of the half-rounded image at the view-space normal +Z, and every covered pixel
// lies within the image's range, so the rim reads finite values.
TEST(gpu_styles, solid_matcap)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(sphere({ 0.0, 0.0, -3.0 }, 1.0, 48, 96));
    scene.materials.push_back(lit_material({ 0.5, 0.5, 0.5 }));
    upload(gpu, scene);
    constexpr uint32_t size = 33;
    frame::FrameDesc f = solid_frame(size, size, frame::SolidColor::Neutral);
    f.look.solid_lighting = frame::SolidLighting::Matcap;
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran(gpu, "matcap"));
    }

    const auto texel = [](uint32_t i, uint32_t j)
    {
        const std::array<double, 2> t = matcap_formula(i, j);
        return std::array<double, 2>{ half_rounded(t[0]), half_rounded(t[1]) };
    };
    // matcap_uv (0.5, 0.5) lies halfway between the centers of texels 127 and 128 on both axes.
    constexpr uint32_t mid = render::MATCAP_SIZE / 2;
    std::array<double, 2> center{};
    for (const uint32_t j : { mid - 1, mid })
    {
        for (const uint32_t i : { mid - 1, mid })
        {
            center[0] += texel(i, j)[0] * 0.25;
            center[1] += texel(i, j)[1] * 0.25;
        }
    }
    const D3 neutral = widen(render::SOLID_NEUTRAL);
    expect_codes(image.at(size / 2, size / 2), solid_of(neutral, center), 1, "matcap center");

    double lo = std::numeric_limits<double>::infinity();
    double hi = 0.0;
    for (uint32_t j = 0; j < render::MATCAP_SIZE; ++j)
    {
        for (uint32_t i = 0; i < render::MATCAP_SIZE; ++i)
        {
            const double value = solid_of(neutral, texel(i, j))[0];
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
    }
    size_t covered = 0;
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            // The disc is 2 units wide in a 3 unit view; its outer pixel ring may cover either way.
            const double r = std::hypot((x + 0.5) - (size / 2.0), (y + 0.5) - (size / 2.0)) * 3.0 / size;
            if (r > 0.97)
            {
                continue;
            }
            ++covered;
            const int code = image.at(x, y)[0];
            ASSERT_TRUE(code >= code_of(lo) - 1 && code <= code_of(hi) + 1);
        }
    }
    ASSERT_TRUE(covered > 300);
    static_cast<void>(gpu.render(f));
    ASSERT_FALSE(ran(gpu, "matcap"));
}

// Unlit shows the base color factor times its texture times the vertex color, whatever the lights.
TEST(gpu_styles, unlit)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    const D3 factor = { 0.9, 0.7, 0.5 };
    upload(gpu, textured_square_scene(factor));
    frame::FrameDesc f = frame_of(16, 12);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0);
    const Pixels plain = pixels_of(gpu.render(f));
    const D3 vertex = { 52428 / 65535.0, 39321 / 65535.0, 1.0 };
    const D3 want = times(times(factor, srgb_unorm({ 180, 120, 60, 255 })), vertex);
    for (uint32_t y = 0; y < plain.height; ++y)
    {
        for (uint32_t x = 0; x < plain.width; ++x)
        {
            expect_codes(plain.at(x, y), want, 1, "unlit");
        }
    }
    f.lights = { directional({ 0.3, -0.4, -1.0 }, 5.0), ambient(1.0f) };
    const Pixels lit = pixels_of(gpu.render(f));
    ASSERT_TRUE(lit.rgba == plain.rgba);
}

// A blend square half over an opaque one: under Solid and Unlit the blend composites the style's
// color at the material's opacity, over the opaque square and over the background.
TEST(gpu_styles, transparency)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    const D3 back = { 0.2, 0.6, 0.3 };
    const D3 front = { 0.9, 0.3, 0.1 };
    constexpr double alpha = 0.375;
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, 0.5, -0.5), square(-2.0, 1.0) };
    prep::Material glass = lit_material(front);
    glass.base_color.w = static_cast<float>(alpha);
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { lit_material(back), glass };
    upload(gpu, scene);
    for (const frame::Style style : { frame::Style::Solid, frame::Style::Unlit })
    {
        frame::FrameDesc f = frame_of(32, 16, 1.0f);
        f.look.style = style;
        add_draw(f, 0, 0);
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        const Pixels image = pixels_of(gpu.render(f));
        const std::array<double, 2> t = studio_of(f.view, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 });
        const D3 behind = style == frame::Style::Solid ? solid_of(back, t) : back;
        const D3 glass_color = style == frame::Style::Solid ? solid_of(front, t) : front;
        const std::string name = style == frame::Style::Solid ? "solid" : "unlit";
        // Pixel (12, 8) is over both squares, (20, 8) over the blend one only.
        expect_codes(image.at(12, 8), mix(behind, glass_color, alpha), 1, name + " over opaque");
        expect_codes(image.at(20, 8), times(glass_color, { alpha, alpha, alpha }), 1, name + " over background");
    }
}

// A masked square with a cut-out texture covers the same pixels under PBR, Solid and Unlit.
TEST(gpu_styles, masked_cutouts)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(square(-3.0, 0.9));
    scene.images.push_back(holed_image());
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 } };
    prep::Material m = lit_material({ 0.8, 0.8, 0.8 });
    m.base_color_texture.texture = 0;
    m.opacity_source = prep::OpacitySource::ColorAlpha;
    m.alpha_class = prep::AlphaClass::Mask;
    scene.materials.push_back(m);
    upload(gpu, scene);
    std::vector<std::vector<bool>> coverage;
    for (const frame::Style style : { frame::Style::Pbr, frame::Style::Solid, frame::Style::Unlit })
    {
        frame::FrameDesc f = frame_of(40, 40, 1.0f);
        f.look.style = style;
        f.lights = { ambient(1.0f) };
        add_draw(f, 0, 0, frame::DrawClass::Mask);
        const Pixels image = pixels_of(gpu.render(f));
        std::vector<bool> covered;
        for (uint32_t y = 0; y < image.height; ++y)
        {
            for (uint32_t x = 0; x < image.width; ++x)
            {
                covered.push_back(!black(image.at(x, y)));
            }
        }
        ASSERT_FALSE(covered[(20 * 40) + 20]);
        ASSERT_TRUE(covered[(20 * 40) + 4]);
        coverage.push_back(std::move(covered));
    }
    ASSERT_TRUE(coverage[0] == coverage[1]);
    ASSERT_TRUE(coverage[0] == coverage[2]);
}

// A smooth sphere under one directional light, orthographic so the view vector is the same at
// every pixel: with flat shading every pixel of a triangle has one value, without it they differ.
TEST(gpu_styles, flat_shading)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(sphere({ 0.0, 0.0, -3.0 }, 1.0, 6, 12));
    scene.materials.push_back(lit_material({ 0.8, 0.8, 0.8 }, 0.7));
    upload(gpu, scene);
    constexpr uint32_t size = 32;
    for (const bool flat : { true, false })
    {
        frame::FrameDesc f = frame_of(size, size, 1.2f);
        f.look.flat_shading = flat;
        f.lights = { directional({ 0.4, -0.5, -1.0 }, 2.0) };
        add_draw(f, 0, 0);
        const Pixels image = pixels_of(gpu.render(f));
        std::map<uint32_t, Pixel> first;
        size_t differing = 0;
        size_t covered = 0;
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const std::optional<render::Hit> hit = gpu.id_at(x, y);
                if (!hit)
                {
                    continue;
                }
                ++covered;
                const auto [at, inserted] = first.try_emplace(hit->primitive, image.at(x, y));
                differing += !inserted && at->second != image.at(x, y) ? 1U : 0U;
            }
        }
        ASSERT_TRUE(covered > 400);
        if (flat)
        {
            ASSERT_EQ(differing, size_t{ 0 });
        }
        else
        {
            ASSERT_TRUE(differing > 100);
        }
    }
}

// With textures off a textured, masked, normal-mapped, emissive and lightmapped square shows what
// the same material without any texture shows; textures back on restore the first image.
TEST(gpu_styles, textures_off)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    prep::PreparedMesh mesh = square(-3.0, 0.9);
    mesh.primitives[0].tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
    scene.meshes.push_back(std::move(mesh));
    scene.images.push_back(holed_image());
    scene.images.push_back(rgba8_image(
        4, 4, false, true,
        [](uint32_t x, uint32_t) { return Texel8{ static_cast<uint8_t>(60 + (x * 40)), 128, 230, 255 }; }
    ));
    scene.images.push_back(constant_image({ 40, 200, 90, 255 }, true, false));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 }, { 1, 0 }, { 2, 0 } };
    prep::Material bare = lit_material({ 0.7, 0.6, 0.5 });
    bare.emissive = { 0.05f, 0.02f, 0.0f };
    bare.alpha_class = prep::AlphaClass::Mask;
    prep::Material textured = bare;
    textured.base_color_texture.texture = 0;
    textured.opacity_source = prep::OpacitySource::ColorAlpha;
    textured.normal_texture.texture = 1;
    textured.emissive_texture.texture = 2;
    prep::LightmapParams lightmap;
    lightmap.texture.texture = 2;
    scene.layer_table.resize(prep::block_words<prep::LightmapParams>());
    std::memcpy(scene.layer_table.data(), &lightmap, sizeof(lightmap));
    textured.layer_mask = 1U << static_cast<uint32_t>(prep::Layer::Lightmap);
    scene.materials = { textured, bare };
    upload(gpu, scene);
    const auto render_with = [&](uint32_t material, bool textures)
    {
        frame::FrameDesc f = frame_of(40, 40, 1.0f);
        f.look.textures = textures;
        f.lights = { directional({ 0.3, -0.4, -1.0 }, 2.0), ambient(0.3f) };
        add_draw(f, 0, material, frame::DrawClass::Mask);
        return pixels_of(gpu.render(f));
    };
    const Pixels on = render_with(0, true);
    ASSERT_TRUE(black(on.at(20, 20)));
    const Pixels off = render_with(0, false);
    const Pixels factors = render_with(1, true);
    ASSERT_TRUE(off.rgba == factors.rgba);
    ASSERT_FALSE(black(off.at(20, 20)));
    ASSERT_TRUE(render_with(0, true).rgba == on.rgba);
}

// A masked caster with a hole over a floor, under a slanted light: the floor under the hole's
// shadow is lit with textures on and shadowed with textures off, which renders the cached map
// again.
TEST(gpu_styles, textures_off_shadows)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-5.0, 4.0), square(-3.0, 1.0, -1.0) };
    scene.images.push_back(holed_image());
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 } };
    prep::Material caster = lit_material({ 0.8, 0.8, 0.8 }, 1.0);
    caster.base_color_texture.texture = 0;
    caster.opacity_source = prep::OpacitySource::ColorAlpha;
    caster.alpha_class = prep::AlphaClass::Mask;
    scene.materials = { lit_material({ 0.8, 0.8, 0.8 }, 1.0), caster };
    upload(gpu, scene);
    // The light moves x by 2 from the caster at z = -3 to the floor at z = -5, so the hole at
    // x = -1 casts its light spot around x = 1, clear of the caster.
    constexpr uint32_t width = 60;
    constexpr uint32_t height = 40;
    constexpr float half = 2.0f;
    const auto frame_with = [&](bool textures)
    {
        frame::FrameDesc f = frame_of(width, height, half);
        f.look.textures = textures;
        f.look.shadows = true;
        f.lights = { directional({ 1.0, 0.0, -1.0 }, 2.0), ambient(0.2f) };
        add_map(f, 0, bounds_of({ -4.0, -4.0, -5.0 }, { 4.0, 4.0, -3.0 }));
        add_draw(f, 0, 0);
        add_draw(f, 1, 1, frame::DrawClass::Mask);
        return f;
    };
    // The pixel over floor point (1, 0), in the hole's spot, and over (1.7, 0), in the shadow.
    const auto pixel_x = [&](double x)
    { return static_cast<uint32_t>(((x / (static_cast<double>(half) * 1.5)) + 1.0) * 0.5 * width); };
    const uint32_t spot = pixel_x(1.0);
    const uint32_t shade = pixel_x(1.7);
    const Pixels on = pixels_of(gpu.render(frame_with(true)));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran(gpu, "shadow maps"));
    }
    ASSERT_TRUE(on.at(spot, height / 2)[0] > on.at(shade, height / 2)[0] + 40);
    const Pixels off = pixels_of(gpu.render(frame_with(false)));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran(gpu, "shadow maps"));
    }
    ASSERT_TRUE(off.at(spot, height / 2) == off.at(shade, height / 2));
    const Pixels again = pixels_of(gpu.render(frame_with(true)));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran(gpu, "shadow maps"));
    }
    ASSERT_TRUE(again.rgba == on.rgba);
}

// Shadow maps run only for PBR surfaces or the ground catcher, and AO also for the Solid style's
// studio lighting. Every frame marks the casters changed, so maps that run render. A map that
// Solid frames skip stays cached while the casters stay, and not once they change.
TEST(gpu_styles, passes_skipped)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-5.0, 4.0), square(-3.0, 1.0) };
    scene.materials = { lit_material({ 0.8, 0.8, 0.8 }) };
    upload(gpu, scene);
    const prep::WorldBounds bounds = bounds_of({ -4.0, -4.0, -5.0 }, { 4.0, 4.0, -3.0 });
    const auto frame_with = [&](frame::Style style, frame::SolidLighting lighting, bool ground, bool changed)
    {
        frame::FrameDesc f = frame_of(32, 24, 2.0f);
        f.look.style = style;
        f.look.solid_lighting = lighting;
        f.look.shadows = true;
        f.look.ao = true;
        f.ao_radius = 0.2f;
        f.dirty.transforms = changed;
        f.lights = { directional({ 0.3, -0.2, -1.0 }, 2.0) };
        add_map(f, 0, bounds);
        add_draw(f, 0, 0);
        add_draw(f, 1, 0);
        if (ground)
        {
            f.ground = { .on = true, .center = { 0.0f, -2.0f, -4.0f }, .half_extent = 10.0f };
        }
        return f;
    };
    struct Case
    {
        frame::Style style;
        frame::SolidLighting lighting;
        bool ground;
        bool shadows;
        bool ao;
    };
    constexpr std::array<Case, 6> cases = { {
        { frame::Style::Pbr, frame::SolidLighting::Studio, false, true, true },
        { frame::Style::Solid, frame::SolidLighting::Studio, false, false, true },
        { frame::Style::Solid, frame::SolidLighting::Matcap, false, false, false },
        { frame::Style::Unlit, frame::SolidLighting::Studio, false, false, false },
        { frame::Style::Solid, frame::SolidLighting::Matcap, true, true, true },
        { frame::Style::Unlit, frame::SolidLighting::Studio, true, true, true },
    } };
    for (size_t k = 0; k < cases.size(); ++k)
    {
        const Case &c = cases.at(k);
        static_cast<void>(gpu.render(frame_with(c.style, c.lighting, c.ground, true)));
        if (!gpu_test::names_passes(gpu))
        {
            SKIP("the device has no timestamps, so frames name no passes");
        }
        ASSERT_TRUE(ran(gpu, "shade"));
        if (ran(gpu, "shadow maps") != c.shadows || ran(gpu, "ao main") != c.ao)
        {
            ASSERT_FAIL("case " + std::to_string(k) + " ran the wrong passes");
        }
    }

    const frame::SolidLighting studio = frame::SolidLighting::Studio;
    static_cast<void>(gpu.render(frame_with(frame::Style::Pbr, studio, false, false)));
    ASSERT_FALSE(ran(gpu, "shadow maps"));
    static_cast<void>(gpu.render(frame_with(frame::Style::Solid, studio, false, false)));
    static_cast<void>(gpu.render(frame_with(frame::Style::Pbr, studio, false, false)));
    ASSERT_FALSE(ran(gpu, "shadow maps"));
    static_cast<void>(gpu.render(frame_with(frame::Style::Solid, studio, false, true)));
    static_cast<void>(gpu.render(frame_with(frame::Style::Pbr, studio, false, false)));
    ASSERT_TRUE(ran(gpu, "shadow maps"));
}

// shade_constants gives each style constant its own id beside the scene and frame ones, none of
// them FRAME_AO's 7.
TEST(gpu_styles, shade_constants)
{
    render::gpu::ShadeVariant v;
    v.style = frame::Style::Solid;
    v.solid_lighting = frame::SolidLighting::Matcap;
    v.solid_color = frame::SolidColor::Random;
    v.flat_shading = true;
    const auto constants = render::gpu::shade_constants(v);
    std::array<uint32_t, render::gpu::SHADE_CONSTANTS> ids{};
    std::ranges::transform(constants, ids.begin(), &render::gpu::SpecConstant::id);
    ASSERT_TRUE((ids == std::array<uint32_t, render::gpu::SHADE_CONSTANTS>{ 0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11 }));
    ASSERT_EQ(constants[7].value, 1U);
    ASSERT_EQ(constants[8].value, 1U);
    ASSERT_EQ(constants[9].value, 2U);
    ASSERT_EQ(constants[10].value, 1U);
}
