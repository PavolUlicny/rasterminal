#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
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
#include "src/render/cpu/frame/matcap.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/image.h"
#include "src/render/styles.h"
#include "src/scene/image.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{
    namespace ref = shared_math_cases::reference;
    using DVec = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;

    constexpr double PI = std::numbers::pi;
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;

    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{});
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // Rows packed tightly, whatever the image's stride.
    std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    Pixel pixel_of(const std::vector<uint8_t> &image, uint32_t width, uint32_t x, uint32_t y)
    {
        const size_t at = ((size_t{ y } * width) + x) * 4;
        return { image[at], image[at + 1], image[at + 2], image[at + 3] };
    }

    // The 8-bit code of a linear display value (shared/background.slang encode_unorm8).
    int code_of(double display)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(std::clamp(display, 0.0, 1.0)) * 255.0) + 0.5));
    }

    // Each channel within `tolerance` codes of the display value `want`, with an opaque alpha.
    void expect_display(const Pixel &got, const DVec &want, int tolerance, const std::string &where)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int expected = code_of(want.at(c));
            if (std::abs(static_cast<int>(got.at(c)) - expected) > tolerance)
            {
                ASSERT_FAIL(
                    where + " channel " + std::to_string(c) + ": " + std::to_string(got.at(c)) +
                    " != " + std::to_string(expected)
                );
            }
        }
        ASSERT_EQ(got[3], uint8_t{ 255 });
    }

    // The eye at the origin looking down -Z, a black background, no tone mapping, exposure 0, no
    // lights and no environment. An orthographic view shows `ymag` units above and below the axis.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = true, float ymag = 1.0f)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(ymag, aspect, ZNEAR, 100.0f)
                                    : perspective_reverse_z(YFOV, aspect, ZNEAR);
        v.projection_kind = orthographic ? scene::Projection::Orthographic : scene::Projection::Perspective;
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

    frame::InstanceTransform moved(float x, float y, float z)
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, x }, vec4{ 0.0f, 1.0f, 0.0f, y }, vec4{ 0.0f, 0.0f, 1.0f, z } };
        return t;
    }

    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const frame::InstanceTransform &instance,
        frame::DrawClass draw_class = frame::DrawClass::Opaque
    )
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
        f.instances.push_back(instance);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A square at depth 0 facing +Z, x and y in [-half, half], with UV set 0 over [0, 1], the
    // tangent along +X and vertex colors that differ at every corner.
    prep::PreparedPrimitive quad(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, -half, 0.0f }, { half, -half, 0.0f }, { half, half, 0.0f }, { -half, half, 0.0f } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.colors = { { 65535, 20000, 30000, 65535 },
                     { 10000, 65535, 40000, 65535 },
                     { 30000, 30000, 65535, 65535 },
                     { 50000, 50000, 10000, 65535 } };
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // A unit sphere at the origin with outward normals, counterclockwise from outside. With an
    // even ring count and a segment count divisible by 4, (0, 0, 1) is a vertex.
    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = PI * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * PI * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
                p.uvs[0].emplace_back(
                    static_cast<float>(s) / static_cast<float>(segments),
                    1.0f - (static_cast<float>(r) / static_cast<float>(rings))
                );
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
        return p;
    }

    prep::Material material(vec3 base, float opacity = 1.0f)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, opacity };
        m.metallic = 0.0f;
        m.roughness = 0.5f;
        return m;
    }

    // An RGBA8 image of `size` texels square with mips, each from `texel(level, u, v)` at its
    // center.
    template <class F> prep::PreparedImage rgba8_image(uint32_t size, F texel)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        image.linear = true;
        for (uint32_t s = size; s >= 1; s /= 2)
        {
            image.levels.push_back({ s, s, image.texels.size() });
            for (uint32_t y = 0; y < s; ++y)
            {
                for (uint32_t x = 0; x < s; ++x)
                {
                    const Pixel p = texel((x + 0.5) / s, (y + 0.5) / s);
                    image.texels.insert(image.texels.end(), p.begin(), p.end());
                }
            }
        }
        image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        return image;
    }

    uint32_t add_texture(prep::PreparedScene &scene, prep::PreparedImage image)
    {
        scene.images.push_back(std::move(image));
        scene.samplers.emplace_back();
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        return static_cast<uint32_t>(scene.textures.size() - 1);
    }

    // Colors that vary over the image, alpha 0 in a disc around its center.
    prep::PreparedImage holed_image()
    {
        return rgba8_image(
            64,
            [](double u, double v)
            {
                const bool hole = std::hypot(u - 0.5, v - 0.5) < 0.25;
                return Pixel{ static_cast<uint8_t>(40 + (180 * u)), static_cast<uint8_t>(220 - (150 * v)), 90,
                              static_cast<uint8_t>(hole ? 0 : 255) };
            }
        );
    }

    // A base color texture with holes read as the mask's opacity, as a cut-out leaf has.
    prep::Material cut_out(prep::PreparedScene &scene, vec3 base)
    {
        prep::Material m = material(base);
        m.base_color_texture.texture = add_texture(scene, holed_image());
        m.opacity_source = prep::OpacitySource::ColorAlpha;
        m.alpha_class = prep::AlphaClass::Mask;
        return m;
    }

    frame::Light directional(vec3 travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = travel;
        l.radiance = { radiance, radiance, radiance };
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

    // Gives light `light` of `f` a map over `bounds`, as frame fits it. The eye is at the world
    // origin.
    void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const frame::ShadowLight placed{ l.type,
                                         {},
                                         normalize(dvec3{ static_cast<double>(l.direction.x),
                                                          static_cast<double>(l.direction.y),
                                                          static_cast<double>(l.direction.z) }),
                                         0.0 };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
        f.look.shadows = true;
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
    }

    prep::WorldBounds bounds_of(const dvec3 &lo, const dvec3 &hi)
    {
        prep::WorldBounds b;
        b.min = lo;
        b.max = hi;
        b.center = (lo + hi) * 0.5;
        b.radius = length(hi - lo) * 0.5;
        return b;
    }

    // An environment of a bright sky above a dark ground, prepared once.
    const prep::Environment &sky_environment()
    {
        static const prep::Environment env = []
        {
            constexpr uint32_t width = 64;
            constexpr uint32_t height = width / 2;
            scene::Image image;
            image.format = scene::PixelFormat::RGBA32F;
            scene::ImageLevel level;
            level.width = width;
            level.height = height;
            level.pixels.resize(size_t{ width } * height * 16);
            for (uint32_t y = 0; y < height; ++y)
            {
                const float sky = y < height / 2 ? 3.0f : 0.2f;
                const std::array<float, 4> texel = { sky, sky * 0.9f, sky * 0.8f, 1.0f };
                for (uint32_t x = 0; x < width; ++x)
                {
                    std::memcpy(level.pixels.data() + (((size_t{ y } * width) + x) * 16), texel.data(), 16);
                }
            }
            image.levels.push_back(std::move(level));
            platform::ThreadPool pool(4);
            platform::Expected<prep::Environment, std::string> made = prep::prepare_environment(image, &pool, nullptr);
            if (!made)
            {
                ASSERT_FAIL("prepare_environment failed: " + made.error());
            }
            return std::move(*made);
        }();
        return env;
    }

    DVec dvec(const vec3 &v)
    {
        return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
    }

    // studio_terms in double for unit normal `n` seen along unit `v` with the rig of an identity
    // view, as (albedo weight, specular radiance).
    std::array<double, 2> studio(const DVec &n, const DVec &v, double ao = 1.0)
    {
        std::array<double, shared_math_cases::SHARED_INPUTS> x{};
        const std::array<DVec, 6> vectors = {
            n, v, dvec(render::STUDIO_KEY), dvec(render::STUDIO_FILL), dvec(render::STUDIO_RIM), DVec{ 0.0, 1.0, 0.0 }
        };
        for (size_t k = 0; k < vectors.size(); ++k)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                x.at((3 * k) + c) = vectors.at(k).at(c);
            }
        }
        x[18] = ao;
        const DVec t = ref::studio_terms(x);
        return { t[0], t[1] };
    }

    DVec lit(const DVec &albedo, const std::array<double, 2> &t)
    {
        return { (albedo[0] * t[0]) + t[1], (albedo[1] * t[0]) + t[1], (albedo[2] * t[0]) + t[1] };
    }

    // The matcap texel (i, j) the double formula gives, before rounding: its x and y.
    std::array<double, 2> matcap_formula(uint32_t i, uint32_t j)
    {
        constexpr double size = render::MATCAP_SIZE;
        const DVec n = ref::matcap_normal((i + 0.5) / size, (j + 0.5) / size);
        return studio(n, { 0.0, 0.0, 1.0 });
    }

    float to_half(double v)
    {
        return prep::half_to_float(prep::float_to_half(static_cast<float>(v)));
    }

    // The rendered image's coverage, from the backend's queries: whether each pixel shows geometry.
    std::vector<bool> coverage(const render::Backend &backend, uint32_t width, uint32_t height)
    {
        std::vector<bool> out;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                out.push_back(backend.id_at(x, y).has_value());
            }
        }
        return out;
    }

    bool has_pass(const render::Backend &backend, const std::string &name)
    {
        return std::ranges::any_of(
            backend.stats().passes, [&](const render::PassTime &p) { return std::string(p.pass) == name; }
        );
    }

    frame::FrameDesc solid(frame::FrameDesc f, frame::SolidColor color, frame::SolidLighting lighting)
    {
        f.look.style = frame::Style::Solid;
        f.look.solid_color = color;
        f.look.solid_lighting = lighting;
        return f;
    }
} // namespace

// A quad facing the eye of an orthographic view takes SOLID_NEUTRAL * t.x + t.y with the rig's
// terms at its normal and the view direction.
TEST(cpu_styles, solid_studio_value)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    scene.materials = { material({ 0.9f, 0.2f, 0.1f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = solid(frame_of(33, 33), frame::SolidColor::Neutral, frame::SolidLighting::Studio);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const DVec want = lit(dvec(render::SOLID_NEUTRAL), studio({ 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 }));
    expect_display(pixel_of(image, 33, 16, 16), want, 1, "center");
}

// Scene lights, the environment and shadows leave Solid surfaces as they are.
TEST(cpu_styles, solid_ignores_lighting)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    scene.meshes.push_back(mesh_of(quad(0.5f)));
    scene.materials = { material({ 0.9f, 0.6f, 0.3f }) };
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prep::brdf_table(nullptr);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const frame::SolidLighting lighting : { frame::SolidLighting::Studio, frame::SolidLighting::Matcap })
    {
        frame::FrameDesc f = solid(frame_of(64, 48), frame::SolidColor::Material, lighting);
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
        add_draw(f, 1, 0, moved(0.3f, 0.2f, -2.0f));
        const std::vector<uint8_t> plain = bytes_of(cpu->render(f));
        f.lights = { directional({ 0.3f, -0.2f, -1.0f }, 20.0f), ambient(2.0f) };
        f.look.environment = 0;
        f.look.environment_intensity = 4.0f;
        add_map(f, 0, bounds_of({ -3.0, -3.0, -3.0 }, { 3.0, 3.0, -2.0 }));
        ASSERT_TRUE(bytes_of(cpu->render(f)) == plain);
        // The same frame in PBR does change.
        f.look.style = frame::Style::Pbr;
        ASSERT_FALSE(bytes_of(cpu->render(f)) == plain);
    }
}

// The Material color is the base color factor alone, without the texture or vertex colors.
TEST(cpu_styles, solid_material_color)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    prep::Material m = material({ 0.8f, 0.3f, 0.2f });
    m.base_color_texture.texture = add_texture(
        scene, rgba8_image(
                   16, [](double u, double v)
                   { return Pixel{ static_cast<uint8_t>(255 * u), static_cast<uint8_t>(255 * v), 40, 255 }; }
               )
    );
    scene.materials = { m };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 32;
    frame::FrameDesc f = solid(frame_of(size, size), frame::SolidColor::Material, frame::SolidLighting::Studio);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            ASSERT_TRUE(pixel_of(image, size, x, y) == pixel_of(image, size, 0, 0));
        }
    }
    const DVec want = lit({ 0.8, 0.3, 0.2 }, studio({ 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 }));
    expect_display(pixel_of(image, size, 0, 0), want, 1, "quad");
}

// Two instances of one mesh take the colors of their own nodes, the same in every frame.
TEST(cpu_styles, solid_random_color)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(0.9f)));
    scene.materials = { material({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 32;
    frame::FrameDesc f = solid(frame_of(width, height), frame::SolidColor::Random, frame::SolidLighting::Studio);
    add_draw(f, 0, 0, moved(-1.0f, 0.0f, -2.0f));
    add_draw(f, 0, 0, moved(1.0f, 0.0f, -2.0f));
    const std::array<uint32_t, 2> nodes = { 7, 1234 };
    f.instance_nodes = { nodes[0], nodes[1] };
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const std::array<double, 2> t = studio({ 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 });
    expect_display(
        pixel_of(image, width, width / 4, height / 2), lit(dvec(render::node_color(nodes[0])), t), 1, "left"
    );
    expect_display(
        pixel_of(image, width, (3 * width) / 4, height / 2), lit(dvec(render::node_color(nodes[1])), t), 1, "right"
    );
    ASSERT_FALSE(pixel_of(image, width, width / 4, height / 2) == pixel_of(image, width, (3 * width) / 4, height / 2));
    ASSERT_TRUE(bytes_of(cpu->render(f)) == image);
}

// A sphere's center reads the matcap's four center texels as rounded to half floats, and its rim
// pixels stay finite.
TEST(cpu_styles, solid_matcap)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(32, 64)));
    scene.materials = { material({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 33;
    frame::FrameDesc f =
        solid(frame_of(size, size, true, 1.2f), frame::SolidColor::Neutral, frame::SolidLighting::Matcap);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // uv (0.5, 0.5) lies between texels 127 and 128 on both axes.
    constexpr uint32_t mid = render::MATCAP_SIZE / 2;
    std::array<double, 2> t{};
    for (const uint32_t j : { mid - 1, mid })
    {
        for (const uint32_t i : { mid - 1, mid })
        {
            const std::array<double, 2> texel = matcap_formula(i, j);
            t[0] += 0.25 * static_cast<double>(to_half(texel[0]));
            t[1] += 0.25 * static_cast<double>(to_half(texel[1]));
        }
    }
    expect_display(pixel_of(image, size, size / 2, size / 2), lit(dvec(render::SOLID_NEUTRAL), t), 1, "center");
    size_t covered = 0;
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            if (!cpu->id_at(x, y))
            {
                continue;
            }
            ++covered;
            const Pixel p = pixel_of(image, size, x, y);
            ASSERT_TRUE(p[0] > 0 && p[1] > 0 && p[2] > 0);
        }
    }
    ASSERT_TRUE(covered > 400);
}

// Every texel of the generated matcap is a half float within half precision of the double
// formula at every compiled level; texels outside the disc show the sphere's rim.
TEST(cpu_styles, matcap_image)
{
    constexpr uint32_t size = render::MATCAP_SIZE;
    for (const render::cpu::Kernels *k : render::cpu::available_kernels())
    {
        const std::vector<float> texels = render::cpu::matcap_image(*k);
        ASSERT_EQ(texels.size(), size_t{ size } * size * 2);
        size_t outside = 0;
        for (uint32_t j = 0; j < size; ++j)
        {
            for (uint32_t i = 0; i < size; ++i)
            {
                const double x = (2.0 * (i + 0.5) / size) - 1.0;
                const double y = 1.0 - (2.0 * (j + 0.5) / size);
                const double r = std::hypot(x, y);
                const DVec n = r > 1.0 ? DVec{ x / r, y / r, 0.0 } : DVec{ x, y, std::sqrt(1.0 - (r * r)) };
                outside += r > 1.0 ? 1 : 0;
                const std::array<double, 2> want = studio(n, { 0.0, 0.0, 1.0 });
                for (size_t c = 0; c < 2; ++c)
                {
                    const float got = texels[(((size_t{ j } * size) + i) * 2) + c];
                    ASSERT_TRUE(to_half(static_cast<double>(got)) == got);
                    // Half of a half's step, and the float evaluation's last bits.
                    const double bound = (std::abs(want.at(c)) * 0x1p-11) + 1e-6;
                    if (!(std::abs(static_cast<double>(got) - want.at(c)) <= bound))
                    {
                        ASSERT_FAIL(
                            "texel " + std::to_string(i) + ", " + std::to_string(j) + " channel " + std::to_string(c) +
                            ": " + std::to_string(got) + " != " + std::to_string(want.at(c))
                        );
                    }
                }
            }
        }
        ASSERT_TRUE(outside > 10000);
    }
}

// Unlit shows factor * texture * vertex color and takes no light.
TEST(cpu_styles, unlit)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(1.0f)));
    prep::Material m = material({ 0.9f, 0.7f, 0.6f });
    const Pixel texel = { 200, 120, 60, 255 };
    m.base_color_texture.texture = add_texture(scene, rgba8_image(4, [&](double, double) { return texel; }));
    scene.materials = { m };
    prep::PreparedPrimitive &p = scene.meshes[0].primitives[0];
    const prep::Color16 vertex = { 40000, 60000, 20000, 65535 };
    p.colors.assign(4, vertex);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 32;
    frame::FrameDesc f = frame_of(size, size, false);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const std::array<double, 3> factor = { 0.9, 0.7, 0.6 };
    const std::array<uint16_t, 3> colors = { vertex.r, vertex.g, vertex.b };
    DVec want{};
    for (size_t c = 0; c < 3; ++c)
    {
        want.at(c) = static_cast<double>(static_cast<float>(factor.at(c))) * ref::srgb_decode(texel.at(c) / 255.0) *
                     (colors.at(c) / 65535.0);
    }
    expect_display(pixel_of(image, size, size / 2, size / 2), want, 1, "center");
    f.lights = { directional({ 0.0f, 0.0f, -1.0f }, 5.0f), ambient(1.0f) };
    ASSERT_TRUE(bytes_of(cpu->render(f)) == image);
}

// A blend quad over an opaque one composites the style's colors at the material's opacity.
TEST(cpu_styles, styles_and_transparency)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    scene.meshes.push_back(mesh_of(quad(0.5f)));
    for (prep::PreparedMesh &mesh : scene.meshes)
    {
        mesh.primitives[0].colors.clear();
    }
    const DVec back = { 0.2, 0.6, 0.9 };
    const DVec front = { 0.9, 0.3, 0.1 };
    constexpr double opacity = 0.4;
    const auto as_float = [](const DVec &c)
    { return vec3{ static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]) }; };
    scene.materials = { material(as_float(back)), material(as_float(front), static_cast<float>(opacity)) };
    scene.materials[1].alpha_class = prep::AlphaClass::Blend;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 32;
    const std::array<double, 2> t = studio({ 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 });
    for (const frame::Style style : { frame::Style::Solid, frame::Style::Unlit })
    {
        frame::FrameDesc f = frame_of(size, size);
        f.look.style = style;
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
        add_draw(f, 1, 1, moved(0.0f, 0.0f, -2.0f), frame::DrawClass::Blend);
        const std::vector<uint8_t> image = bytes_of(cpu->render(f));
        const auto color = [&](const DVec &albedo)
        {
            const DVec rounded = dvec(as_float(albedo));
            return style == frame::Style::Solid ? lit(rounded, t) : rounded;
        };
        const DVec b = color(back);
        const DVec c = color(front);
        const DVec want = { (opacity * c[0]) + ((1.0 - opacity) * b[0]), (opacity * c[1]) + ((1.0 - opacity) * b[1]),
                            (opacity * c[2]) + ((1.0 - opacity) * b[2]) };
        const std::string name = style == frame::Style::Solid ? "solid" : "unlit";
        expect_display(pixel_of(image, size, size / 2, size / 2), want, 1, name + " through the blend");
        expect_display(pixel_of(image, size, 1, 1), b, 1, name + " beside it");
    }
}

// A masked quad with a cut-out texture covers the same pixels in PBR, Solid and Unlit.
TEST(cpu_styles, masked_cut_outs_in_every_style)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(1.0f)));
    scene.materials = { cut_out(scene, { 0.8f, 0.8f, 0.8f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 48;
    std::optional<std::vector<bool>> first;
    for (const frame::Style style : { frame::Style::Pbr, frame::Style::Solid, frame::Style::Unlit })
    {
        frame::FrameDesc f = frame_of(size, size, false);
        f.look.style = style;
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.5f), frame::DrawClass::Mask);
        static_cast<void>(cpu->render(f));
        const std::vector<bool> covered = coverage(*cpu, size, size);
        if (!first)
        {
            first = covered;
            // The hole and the quad around it.
            ASSERT_FALSE(covered[(size_t{ size / 2 } * size) + (size / 2)]);
            ASSERT_TRUE(std::ranges::count(covered, true) > 200);
        }
        ASSERT_TRUE(covered == *first);
    }
}

// With flat shading every pixel of a triangle of a smooth sphere lit by a directional light has
// one value in an orthographic view; without it they differ.
TEST(cpu_styles, flat_shading)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(6, 8)));
    scene.materials = { material({ 0.8f, 0.6f, 0.4f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 64;
    for (const bool flat : { true, false })
    {
        for (const frame::Style style : { frame::Style::Pbr, frame::Style::Solid })
        {
            frame::FrameDesc f = frame_of(size, size, true, 1.1f);
            f.look.style = style;
            f.look.flat_shading = flat;
            add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
            f.lights = { directional({ 0.4f, -0.5f, -1.0f }, 3.0f) };
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            std::map<uint32_t, Pixel> seen;
            bool differs = false;
            for (uint32_t y = 0; y < size; ++y)
            {
                for (uint32_t x = 0; x < size; ++x)
                {
                    const std::optional<render::Hit> hit = cpu->id_at(x, y);
                    if (!hit)
                    {
                        continue;
                    }
                    const Pixel p = pixel_of(image, size, x, y);
                    const auto [at, added] = seen.emplace(hit->primitive, p);
                    differs = differs || (!added && at->second != p);
                }
            }
            ASSERT_TRUE(seen.size() > 20);
            ASSERT_EQ(differs, !flat);
        }
    }
}

// Textures off leaves the factors alone: a textured, masked, normal-mapped, emissive quad draws as
// the same material without textures, and turning them on again restores the textured bytes.
TEST(cpu_styles, textures_off)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(1.0f)));
    prep::Material textured = cut_out(scene, { 0.7f, 0.5f, 0.3f });
    textured.normal_texture.texture = add_texture(
        scene,
        rgba8_image(8, [](double u, double) { return Pixel{ static_cast<uint8_t>(90 + (80 * u)), 140, 230, 255 }; })
    );
    textured.emissive = { 0.3f, 0.2f, 0.1f };
    textured.emissive_texture.texture = add_texture(
        scene, rgba8_image(8, [](double, double v) { return Pixel{ 255, static_cast<uint8_t>(255 * v), 0, 255 }; })
    );
    prep::Material plain = textured;
    plain.base_color_texture = {};
    plain.normal_texture = {};
    plain.emissive_texture = {};
    scene.materials = { textured, plain };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t size = 48;
    const auto image_of = [&](uint32_t material, bool textures, frame::Style style)
    {
        frame::FrameDesc f = frame_of(size, size, false);
        f.look.style = style;
        f.look.textures = textures;
        add_draw(f, 0, material, moved(0.0f, 0.0f, -2.5f), frame::DrawClass::Mask);
        f.lights = { directional({ 0.3f, -0.4f, -1.0f }, 2.0f), ambient(0.3f) };
        return bytes_of(cpu->render(f));
    };
    for (const frame::Style style : { frame::Style::Pbr, frame::Style::Unlit })
    {
        const std::vector<uint8_t> on = image_of(0, true, style);
        const std::vector<uint8_t> off = image_of(0, false, style);
        ASSERT_FALSE(off == on);
        ASSERT_TRUE(off == image_of(1, true, style));
        ASSERT_TRUE(image_of(0, true, style) == on);
    }
}

// A masked caster's shadow follows the textures toggle: the cached map renders again, and without
// textures it is that of the same material without them.
TEST(cpu_styles, textures_off_and_shadows)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    scene.meshes.push_back(mesh_of(quad(0.6f)));
    for (prep::PreparedMesh &mesh : scene.meshes)
    {
        mesh.primitives[0].colors.clear();
    }
    scene.materials = { material({ 0.8f, 0.8f, 0.8f }), cut_out(scene, { 0.8f, 0.8f, 0.8f }) };
    prep::Material untextured = scene.materials[1];
    untextured.base_color_texture = {};
    scene.materials.push_back(untextured);
    constexpr uint32_t size = 64;
    const auto frame_with = [&](bool textures, uint32_t caster = 1)
    {
        frame::FrameDesc f = frame_of(size, size, false);
        f.look.textures = textures;
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -4.0f));
        add_draw(f, 1, caster, moved(-0.4f, 0.0f, -3.0f), frame::DrawClass::Mask);
        f.lights = { directional({ 0.6f, 0.0f, -1.0f }, 2.0f), ambient(0.2f) };
        add_map(f, 0, bounds_of({ -3.0, -3.0, -4.0 }, { 3.0, 3.0, -3.0 }));
        return f;
    };
    const auto fresh = [&](const frame::FrameDesc &f)
    {
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        return bytes_of(cpu->render(f));
    };
    const std::vector<uint8_t> on = fresh(frame_with(true));
    const std::vector<uint8_t> off = fresh(frame_with(false));
    ASSERT_FALSE(off == on);
    ASSERT_TRUE(off == fresh(frame_with(true, 2)));
    frame::FrameDesc unshadowed = frame_with(false);
    unshadowed.look.shadows = false;
    unshadowed.shadow_maps.clear();
    unshadowed.lights[0].shadow_map = scene::NONE;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    ASSERT_FALSE(bytes_of(cpu->render(unshadowed)) == off);
    ASSERT_TRUE(bytes_of(cpu->render(frame_with(true))) == on);
    ASSERT_TRUE(bytes_of(cpu->render(frame_with(false))) == off);
    ASSERT_TRUE(has_pass(*cpu, "shadow maps"));
    ASSERT_TRUE(bytes_of(cpu->render(frame_with(true))) == on);
    ASSERT_TRUE(has_pass(*cpu, "shadow maps"));
}

// Shadow maps run only for PBR surfaces or the ground, and AO also for Solid studio surfaces. A map
// skipped while still valid stays cached.
TEST(cpu_styles, passes_skipped)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(3.0f)));
    scene.meshes.push_back(mesh_of(quad(0.6f)));
    scene.materials = { material({ 0.8f, 0.8f, 0.8f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64, false);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -4.0f));
    add_draw(f, 1, 0, moved(0.0f, 0.0f, -3.0f));
    f.lights = { directional({ 0.3f, 0.0f, -1.0f }, 2.0f) };
    add_map(f, 0, bounds_of({ -3.0, -3.0, -4.0 }, { 3.0, 3.0, -3.0 }));
    f.look.ao = true;
    f.ao_radius = 0.5f;
    struct Case
    {
        frame::Style style;
        frame::SolidLighting lighting;
        bool ao;
    };
    for (const Case c : { Case{ frame::Style::Solid, frame::SolidLighting::Studio, true },
                          Case{ frame::Style::Solid, frame::SolidLighting::Matcap, false },
                          Case{ frame::Style::Unlit, frame::SolidLighting::Studio, false } })
    {
        f.look.style = c.style;
        f.look.solid_lighting = c.lighting;
        static_cast<void>(cpu->render(f));
        ASSERT_FALSE(has_pass(*cpu, "shadow maps"));
        ASSERT_EQ(has_pass(*cpu, "ao"), c.ao);
        ASSERT_EQ(has_pass(*cpu, "ao prepass"), c.ao);
    }
    // The map was never rendered: the first PBR frame renders it, a skipped frame keeps it.
    f.look.style = frame::Style::Pbr;
    static_cast<void>(cpu->render(f));
    ASSERT_TRUE(has_pass(*cpu, "shadow maps"));
    ASSERT_TRUE(has_pass(*cpu, "ao"));
    f.look.style = frame::Style::Unlit;
    static_cast<void>(cpu->render(f));
    f.look.style = frame::Style::Pbr;
    static_cast<void>(cpu->render(f));
    ASSERT_FALSE(has_pass(*cpu, "shadow maps"));
    // Casters that change in a skipped frame leave no valid map behind.
    f.look.style = frame::Style::Unlit;
    f.dirty.transforms = true;
    static_cast<void>(cpu->render(f));
    f.dirty.transforms = false;
    f.look.style = frame::Style::Pbr;
    static_cast<void>(cpu->render(f));
    ASSERT_TRUE(has_pass(*cpu, "shadow maps"));
    // The ground reads both.
    f.look.style = frame::Style::Unlit;
    f.ground.on = true;
    f.ground.center = { 0.0f, -1.0f, -3.5f };
    f.ground.half_extent = 5.0f;
    f.dirty.transforms = true;
    static_cast<void>(cpu->render(f));
    ASSERT_TRUE(has_pass(*cpu, "shadow maps"));
    ASSERT_TRUE(has_pass(*cpu, "ao"));
}
