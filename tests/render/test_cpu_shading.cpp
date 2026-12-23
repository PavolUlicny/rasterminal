#include "tests/random.h"
#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/cpu/scene/shade_inputs.h"
#include "src/render/image.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "tests/parity/image_diff.h"
#include "tests/render/cpu/probes.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/cpu/tile_planes.h"
#include "tests/render/gpu_test.h"
#include "tests/render/transmission_materials.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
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

    DVec operator+(const DVec &a, const DVec &b)
    {
        return { a[0] + b[0], a[1] + b[1], a[2] + b[2] };
    }
    DVec operator-(const DVec &a, const DVec &b)
    {
        return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
    }
    DVec operator*(const DVec &a, double s)
    {
        return { a[0] * s, a[1] * s, a[2] * s };
    }
    double dot3(const DVec &a, const DVec &b)
    {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    }
    DVec cross3(const DVec &a, const DVec &b)
    {
        return { (a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0]) };
    }
    DVec unit3(const DVec &v)
    {
        return v * (1.0 / std::sqrt(dot3(v, v)));
    }
    double dbl(float f)
    {
        return static_cast<double>(f);
    }
    DVec wide(const vec3 &v)
    {
        return { dbl(v.x), dbl(v.y), dbl(v.z) };
    }
    double clamp01(double x)
    {
        return std::clamp(x, 0.0, 1.0);
    }

    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool, render::CpuIsa isa = render::CpuIsa::Best)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{ .isa = isa });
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
        const platform::Progress::Snapshot s = progress.snapshot();
        ASSERT_EQ(s.done, s.total);
    }

    Pixel pixel(const render::Image &image, uint32_t x, uint32_t y)
    {
        const uint8_t *p = image.row(y) + (size_t{ x } * 4);
        return { p[0], p[1], p[2], p[3] };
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

    // The 8-bit code of a linear display value (shared/background.slang encode_unorm8).
    int code_of(double display)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(clamp01(display)) * 255.0) + 0.5));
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

    // Turns +X toward -Z by `radians` about +Y; column-major.
    mat4 rotation_y(float radians)
    {
        mat4 m = mat4::identity();
        m.m[0][0] = std::cos(radians);
        m.m[0][2] = -std::sin(radians);
        m.m[2][0] = std::sin(radians);
        m.m[2][2] = std::cos(radians);
        return m;
    }

    // The eye at the origin looking down -Z, a black background, no tone mapping, no lights and
    // no environment.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = false, float ymag = 1.0f)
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

    frame::InstanceTransform rows_of(const std::array<std::array<float, 4>, 3> &rows)
    {
        frame::InstanceTransform t;
        for (size_t r = 0; r < 3; ++r)
        {
            t.rows.at(r) = { rows.at(r)[0], rows.at(r)[1], rows.at(r)[2], rows.at(r)[3] };
        }
        return t;
    }

    frame::InstanceTransform identity()
    {
        return rows_of({ { { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, 0.0f } } });
    }

    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const frame::InstanceTransform &instance,
        bool flip_winding = false
    )
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.primitive = 0;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.flip_winding = flip_winding;
        f.draws.push_back(draw);
        f.instances.push_back(instance);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A square at depth z facing +Z, x and y in [-half, half], u along x and v along y from
    // `uv0` with `uv_scale` per unit.
    prep::PreparedPrimitive quad(float z, float half, vec2 uv0 = {}, float uv_scale = 0.0f)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, -half, z }, { half, -half, z }, { half, half, z }, { -half, half, z } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.uvs.emplace_back();
        for (const vec3 &q : p.positions)
        {
            const vec2 uv = { uv0.x + ((q.x + half) * uv_scale), uv0.y + ((q.y + half) * uv_scale) };
            p.uvs[0].push_back(uv);
        }
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // A unit sphere at the origin with outward normals, counterclockwise from outside.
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
                const vec2 uv = { static_cast<float>(s) / static_cast<float>(segments),
                                  1.0f - (static_cast<float>(r) / static_cast<float>(rings)) };
                p.uvs[0].push_back(uv);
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

    prep::Material material(vec3 base, float metallic, float roughness)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, 1.0f };
        m.metallic = metallic;
        m.roughness = roughness;
        return m;
    }

    prep::Material glow(vec3 emissive)
    {
        prep::Material m = material({ 0.0f, 0.0f, 0.0f }, 0.0f, 1.0f);
        m.emissive = emissive;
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

    // The camera-space direction through render pixel center (x, y) of a perspective frame_of.
    DVec ray_of(uint32_t width, uint32_t height, double x, double y)
    {
        const double t = std::tan(static_cast<double>(YFOV) * 0.5);
        const double aspect = static_cast<double>(width) / height;
        return { ((2.0 * (x + 0.5) / width) - 1.0) * t * aspect, (1.0 - (2.0 * (y + 0.5) / height)) * t, -1.0 };
    }

    // brdf_direct at a point with the kernel's clamps, times the light's radiance.
    DVec direct(const prep::Material &m, const DVec &n, const DVec &v, const DVec &l, double radiance)
    {
        const DVec h = unit3(l + v);
        const double f0 = ref::f0_from_ior(dbl(m.ior));
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        x = { dbl(m.base_color.x),
              dbl(m.base_color.y),
              dbl(m.base_color.z),
              dbl(m.metallic),
              dbl(m.roughness),
              f0,
              f0,
              f0,
              1.0,
              clamp01(dot3(n, l)),
              std::clamp(dot3(n, v), 1e-4, 1.0),
              clamp01(dot3(n, h)),
              clamp01(dot3(v, h)),
              1.0 };
        return ref::brdf_direct(x) * radiance;
    }

    // An image of `levels` RGBA8 levels, each from `texel(level, x, y)`, with mips halving from
    // `size`. Materials may read it as sRGB color and as linear data.
    template <class F> prep::PreparedImage rgba8_image(uint32_t size, uint32_t levels, F texel)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        image.linear = true;
        for (uint32_t k = 0; k < levels; ++k)
        {
            const uint32_t s = std::max<uint32_t>(1, size >> k);
            image.levels.push_back({ s, s, image.texels.size() });
            for (uint32_t y = 0; y < s; ++y)
            {
                for (uint32_t x = 0; x < s; ++x)
                {
                    const Pixel p = texel(k, x, y);
                    image.texels.insert(image.texels.end(), p.begin(), p.end());
                }
            }
        }
        image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        return image;
    }

    // A scene whose environment 0 is prepared from a `width` by `height / 2` equirectangular
    // image of `radiance(direction)`.
    template <class F> prep::Environment prepared_environment(uint32_t width, F radiance)
    {
        const uint32_t height = width / 2;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        scene::ImageLevel level;
        level.width = width;
        level.height = height;
        level.pixels.resize(size_t{ width } * height * 16);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const double theta = PI * (y + 0.5) / height;
                const double phi = 2.0 * PI * (((x + 0.5) / width) - 0.5);
                const DVec d = { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                const DVec c = radiance(d);
                const std::array<float, 4> texel = { static_cast<float>(c[0]), static_cast<float>(c[1]),
                                                     static_cast<float>(c[2]), 1.0f };
                std::memcpy(level.pixels.data() + (((size_t{ y } * width) + x) * 16), texel.data(), 16);
            }
        }
        image.levels.push_back(std::move(level));
        platform::ThreadPool pool(4);
        platform::Expected<prep::Environment, std::string> env = prep::prepare_environment(image, &pool, nullptr);
        if (!env)
        {
            ASSERT_FAIL("prepare_environment failed: " + env.error());
        }
        return std::move(*env);
    }

    DVec sky(const DVec &d)
    {
        return { 0.6 + (0.4 * d[0]), 0.5 + (0.3 * d[1]), 0.55 + (0.35 * d[2]) };
    }

    // The sky environment, prepared once for the tests that share it.
    const prep::Environment &sky_environment()
    {
        static const prep::Environment env = prepared_environment(64, sky);
        return env;
    }

    // The split-sum table that preparation gives every scene with environments.
    const std::shared_ptr<const prep::PreparedImage> &prepared_brdf()
    {
        static const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(nullptr);
        return table;
    }

    // The split-sum table's (scale, bias) channel at (n_dot_v, roughness), bilinear through texel
    // centers.
    double brdf_lut(const prep::PreparedImage &table, double n_dot_v, double roughness, size_t channel)
    {
        const uint32_t n = table.levels[0].width;
        const auto at = [&](int64_t x, int64_t y)
        {
            x = std::clamp<int64_t>(x, 0, n - 1);
            y = std::clamp<int64_t>(y, 0, n - 1);
            uint16_t half = 0;
            std::memcpy(
                &half,
                table.texels.data() + (((static_cast<size_t>(y) * n) + static_cast<size_t>(x)) * 8) + (channel * 2), 2
            );
            return static_cast<double>(prep::half_to_float(half));
        };
        const double fx = (n_dot_v * n) - 0.5;
        const double fy = (roughness * n) - 0.5;
        const auto x0 = static_cast<int64_t>(std::floor(fx));
        const auto y0 = static_cast<int64_t>(std::floor(fy));
        const double ax = fx - std::floor(fx);
        const double ay = fy - std::floor(fy);
        const double top = at(x0, y0) + ((at(x0 + 1, y0) - at(x0, y0)) * ax);
        const double bottom = at(x0, y0 + 1) + ((at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * ax);
        return top + ((bottom - top) * ay);
    }

    // A scene of shaded spheres and a plane in the sky environment, with every core texture, for
    // the determinism and agreement tests.
    prep::PreparedScene busy_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(sphere(24, 48)));
        scene.meshes.push_back(mesh_of(quad(0.0f, 1.0f, { 0.0f, 0.0f }, 4.0f)));
        // Levels 0 to 3 sample one function of the texture coordinate (later levels keep one texel
        // per cell), so the level blend weight, which GPUs round their own way, barely matters.
        scene.images.push_back(rgba8_image(
            64, 7,
            [](uint32_t k, uint32_t x, uint32_t y)
            {
                const uint32_t cell = std::max<uint32_t>(1, 8U >> k);
                const auto c = static_cast<uint8_t>(((((x / cell) + (y / cell)) % 2) * 100) + 80);
                return Pixel{ c, static_cast<uint8_t>(255 - c), static_cast<uint8_t>((x << k) * 3), 255 };
            }
        ));
        scene.samplers.push_back({});
        scene.textures.push_back({ 0, 0 });
        prep::Material textured = material({ 0.9f, 0.8f, 0.7f }, 0.3f, 0.6f);
        textured.base_color_texture.texture = 0;
        textured.metallic_texture.texture = 0;
        textured.metallic_texture.channel = static_cast<uint32_t>(prep::Channel::B);
        textured.roughness_texture.texture = 0;
        textured.roughness_texture.channel = static_cast<uint32_t>(prep::Channel::G);
        textured.emissive_texture.texture = 0;
        textured.emissive_texture.transform = { 2.0f, 0.0f, 0.1f, 0.0f, 2.0f, 0.3f };
        textured.emissive = { 0.05f, 0.02f, 0.0f };
        scene.materials = { material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f), textured,
                            material({ 0.95f, 0.6f, 0.3f }, 1.0f, 0.25f) };
        scene.environments.push_back(sky_environment());
        scene.brdf_table = prepared_brdf();
        return scene;
    }

    frame::FrameDesc busy_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.background = frame::Background::Environment;
        f.look.environment = 0;
        f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
        f.environment_rotation = rotation_y(0.7f);
        add_draw(
            f, 0, 1,
            rows_of({ { { 1.0f, 0.0f, 0.0f, -1.1f }, { 0.0f, 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, -4.0f } } })
        );
        add_draw(
            f, 0, 2,
            rows_of({ { { 0.8f, 0.0f, 0.0f, 1.1f }, { 0.0f, 0.8f, 0.0f, 0.2f }, { 0.0f, 0.0f, 0.8f, -3.5f } } })
        );
        add_draw(
            f, 1, 1,
            rows_of({ { { 3.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 3.0f, -1.2f }, { 0.0f, -3.0f, 0.0f, -4.0f } } })
        );
        frame::Light point;
        point.type = frame::LightType::Point;
        point.position = { 0.5f, 1.5f, -2.5f };
        point.radiance = { 6.0f, 5.0f, 4.0f };
        point.range = 8.0f;
        f.lights.push_back(point);
        frame::Light spot = point;
        spot.type = frame::LightType::Spot;
        spot.position = { -1.0f, 1.0f, -2.0f };
        spot.direction = { 0.0f, -0.6f, -0.8f };
        spot.inner_cone = 0.3f;
        spot.outer_cone = 0.6f;
        f.lights.push_back(spot);
        f.lights.push_back(directional({ -0.3f, -0.8f, -0.5f }, 1.5f));
        return f;
    }
} // namespace

// Perspective-correct interpolation: UVs through a gradient emissive texture whose value is the
// coordinate itself, vertex colors under an ambient light, and vertex normals under a directional
// light, against barycentrics from the exact ray and triangle intersection.
TEST(cpu_shading, reconstruction)
{
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 72;
    const std::array<DVec, 3> corner = { DVec{ -1.5, -1.0, -3.0 }, DVec{ 1.5, -1.2, -5.0 }, DVec{ 0.2, 1.4, -4.0 } };
    const std::array<vec2, 3> uv = { vec2{ 0.1f, 0.1f }, vec2{ 0.9f, 0.2f }, vec2{ 0.4f, 0.9f } };
    const std::array<DVec, 3> normal = { DVec{ 0.0, 0.0, 1.0 }, unit3({ 0.5, 0.0, 1.0 }), unit3({ -0.3, 0.6, 1.0 }) };

    prep::PreparedPrimitive tri;
    tri.uvs.emplace_back();
    for (size_t k = 0; k < 3; ++k)
    {
        const vec3 position = { static_cast<float>(corner.at(k)[0]), static_cast<float>(corner.at(k)[1]),
                                static_cast<float>(corner.at(k)[2]) };
        const vec3 n = { static_cast<float>(normal.at(k)[0]), static_cast<float>(normal.at(k)[1]),
                         static_cast<float>(normal.at(k)[2]) };
        tri.positions.push_back(position);
        tri.normals.push_back(n);
        tri.uvs[0].push_back(uv.at(k));
        prep::Color16 color{ 0, 0, 0, 65535 };
        (k == 0 ? color.r : (k == 1 ? color.g : color.b)) = 65535;
        tri.colors.push_back(color);
    }
    tri.indices = { 0, 1, 2 };

    // Texel (x, y) holds its center, so bilinear reads return the coordinate exactly.
    constexpr uint32_t size = 64;
    prep::PreparedImage gradient;
    gradient.format = prep::TexelFormat::RGBA32F;
    gradient.linear = true;
    gradient.levels.push_back({ size, size, 0 });
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            const std::array<float, 4> texel = { (static_cast<float>(x) + 0.5f) / size,
                                                 (static_cast<float>(y) + 0.5f) / size, 0.0f, 1.0f };
            gradient.texels.resize(gradient.texels.size() + sizeof(texel));
            std::memcpy(gradient.texels.data() + gradient.texels.size() - sizeof(texel), texel.data(), sizeof(texel));
        }
    }
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(tri));
    scene.images.push_back(gradient);
    prep::Sampler sampler;
    sampler.wrap_u = prep::Wrap::ClampToEdge;
    sampler.wrap_v = prep::Wrap::ClampToEdge;
    scene.samplers.push_back(sampler);
    scene.textures.push_back({ 0, 0 });
    prep::Material coordinates = glow({ 1.0f, 1.0f, 1.0f });
    coordinates.emissive_texture.texture = 0;
    const prep::Material colored = material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f);
    const prep::Material lit = material({ 0.6f, 0.6f, 0.6f }, 0.0f, 0.6f);
    scene.materials = { coordinates, colored, lit };

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const vec3 travel = { 0.2f, -0.3f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    for (uint32_t m = 0; m < 3; ++m)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0, m, identity());
        f.lights.push_back(m == 1 ? ambient(1.0f) : directional(travel, 2.0f));
        if (m == 0)
        {
            f.lights.clear();
        }
        const render::Image &image = cpu->render(f);
        const DVec face = cross3(corner[1] - corner[0], corner[2] - corner[0]);
        size_t checked = 0;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const DVec dir = ray_of(width, height, x, y);
                const DVec p = dir * (dot3(face, corner[0]) / dot3(face, dir));
                std::array<double, 3> b{};
                for (size_t k = 0; k < 3; ++k)
                {
                    b.at(k) =
                        dot3(face, cross3(corner.at((k + 1) % 3) - p, corner.at((k + 2) % 3) - p)) / dot3(face, face);
                }
                if (*std::ranges::min_element(b) < 0.02)
                {
                    continue;
                }
                DVec want{};
                if (m == 0)
                {
                    double u = 0.0;
                    double v = 0.0;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        u += b.at(k) * static_cast<double>(uv.at(k).x);
                        v += b.at(k) * static_cast<double>(uv.at(k).y);
                    }
                    want = { u, 1.0 - v, 0.0 };
                }
                else if (m == 1)
                {
                    want = { b[0], b[1], b[2] };
                }
                else
                {
                    // Vertex color 0 tints the base color.
                    prep::Material tinted = lit;
                    tinted.base_color = { lit.base_color.x * static_cast<float>(b[0]),
                                          lit.base_color.y * static_cast<float>(b[1]),
                                          lit.base_color.z * static_cast<float>(b[2]), 1.0f };
                    const DVec n = unit3((normal[0] * b[0]) + (normal[1] * b[1]) + (normal[2] * b[2]));
                    want = direct(tinted, n, unit3(p * -1.0), to_light, 2.0);
                }
                expect_display(
                    pixel(image, x, y), want, 1,
                    "material " + std::to_string(m) + " at " + std::to_string(x) + "," + std::to_string(y)
                );
                ++checked;
            }
        }
        ASSERT_TRUE(checked > 500);
    }
}

// A plane facing a directional light at a known angle, against brdf_direct times the radiance.
TEST(cpu_shading, directional_light)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-static_cast<float>(depth), 10.0f)));
    for (const float metallic : { 0.0f, 1.0f })
    {
        for (const float roughness : { 0.5f, 1.0f })
        {
            scene.materials.push_back(material({ 0.8f, 0.6f, 0.4f }, metallic, roughness));
        }
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const vec3 travel = { 0.3f, -0.4f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    for (uint32_t m = 0; m < scene.materials.size(); ++m)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.exposure = -1.0f;
        add_draw(f, 0, m, identity());
        f.lights.push_back(directional(travel, 1.5f));
        const render::Image &image = cpu->render(f);
        for (uint32_t y = 0; y < height; y += 3)
        {
            for (uint32_t x = 0; x < width; x += 3)
            {
                const DVec p = ray_of(width, height, x, y) * depth;
                const DVec want = direct(scene.materials[m], { 0.0, 0.0, 1.0 }, unit3(p * -1.0), to_light, 1.5) * 0.5;
                expect_display(
                    pixel(image, x, y), want, 1,
                    "material " + std::to_string(m) + " at " + std::to_string(x) + "," + std::to_string(y)
                );
            }
        }
    }
}

// Point lights with a range and each falloff, and a spot whose cone edges cross the plane.
TEST(cpu_shading, point_and_spot)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-static_cast<float>(depth), 10.0f)));
    scene.materials.push_back(material({ 0.7f, 0.7f, 0.7f }, 0.0f, 0.8f));
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    std::vector<frame::Light> lights;
    frame::Light ranged;
    ranged.position = { 0.3f, 0.2f, -2.0f };
    ranged.radiance = { 1.5f, 1.5f, 1.5f };
    ranged.range = 2.0f;
    lights.push_back(ranged);
    frame::Light linear = ranged;
    linear.decay = scene::LightDecay::Linear;
    linear.range = std::numeric_limits<float>::infinity();
    lights.push_back(linear);
    frame::Light cubic = linear;
    cubic.decay = scene::LightDecay::Cubic;
    lights.push_back(cubic);
    frame::Light attenuated = linear;
    attenuated.has_attenuation = true;
    attenuated.attenuation = { 1.0f, 0.2f, 0.5f };
    lights.push_back(attenuated);
    frame::Light spot = linear;
    spot.type = frame::LightType::Spot;
    spot.decay = scene::LightDecay::Quadratic;
    spot.position = { 0.0f, 0.0f, -1.0f };
    spot.direction = { 0.1f, 0.0f, -1.0f };
    spot.inner_cone = 0.25f;
    spot.outer_cone = 0.4f;
    spot.radiance = { 3.0f, 3.0f, 3.0f };
    lights.push_back(spot);

    for (size_t i = 0; i < lights.size(); ++i)
    {
        const frame::Light &light = lights[i];
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0, 0, identity());
        f.lights.push_back(light);
        const render::Image &image = cpu->render(f);
        const DVec travel = unit3(wide(light.direction));
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const DVec p = ray_of(width, height, x, y) * depth;
                const DVec to_light = wide(light.position) - p;
                const double distance = std::sqrt(dot3(to_light, to_light));
                const DVec l = to_light * (1.0 / distance);
                double falloff = light.has_attenuation ? ref::attenuation_falloff(
                                                             distance, dbl(light.attenuation.x),
                                                             dbl(light.attenuation.y), dbl(light.attenuation.z)
                                                         )
                                                       : ref::decay_falloff(distance, static_cast<int>(light.decay));
                falloff *=
                    ref::range_window(distance, std::isfinite(light.range) ? static_cast<double>(light.range) : 0.0);
                if (light.type == frame::LightType::Spot)
                {
                    falloff *= ref::spot_cone(
                        dot3(travel, l * -1.0), std::cos(static_cast<double>(light.outer_cone)),
                        std::cos(static_cast<double>(light.inner_cone))
                    );
                }
                const DVec want =
                    direct(scene.materials[0], { 0.0, 0.0, 1.0 }, unit3(p * -1.0), l, dbl(light.radiance.x)) * falloff;
                expect_display(
                    pixel(image, x, y), want, 1,
                    "light " + std::to_string(i) + " at " + std::to_string(x) + "," + std::to_string(y)
                );
            }
        }
    }
}

// A sphere under a uniform environment of radiance 1: metals and white dielectrics reflect all
// of it (the white furnace, within 3%), and a gray dielectric matches ibl_radiance on the BRDF
// table's values.
TEST(cpu_shading, uniform_environment)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 64;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    scene.materials = { material({ 1.0f, 1.0f, 1.0f }, 1.0f, 0.5f), material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f),
                        material({ 1.0f, 1.0f, 1.0f }, 1.0f, 0.1f), material({ 0.5f, 0.5f, 0.5f }, 0.0f, 1.0f) };
    scene.environments.push_back(prepared_environment(32, [](const DVec &) { return DVec{ 1.0, 1.0, 1.0 }; }));
    const std::shared_ptr<const prep::PreparedImage> &table = prepared_brdf();
    scene.brdf_table = table;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    const auto lut = [&](double n_dot_v, double roughness, size_t channel)
    { return brdf_lut(*table, n_dot_v, roughness, channel); };

    constexpr double depth = 3.0;
    for (uint32_t m = 0; m < scene.materials.size(); ++m)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.environment = 0;
        f.look.exposure = -1.0f;
        add_draw(
            f, 0, m,
            rows_of({ { { 1.0f, 0.0f, 0.0f, 0.0f },
                        { 0.0f, 1.0f, 0.0f, 0.0f },
                        { 0.0f, 0.0f, 1.0f, -static_cast<float>(depth) } } })
        );
        const render::Image &image = cpu->render(f);
        const prep::Material &mat = scene.materials[m];
        size_t checked = 0;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                // The ray's hit on the analytic sphere, kept away from the silhouette.
                const DVec dir = unit3(ray_of(width, height, x, y));
                const DVec center = { 0.0, 0.0, -depth };
                const double along = dot3(dir, center);
                const double miss = dot3(center, center) - (along * along);
                if (miss > 0.8)
                {
                    continue;
                }
                const DVec p = dir * (along - std::sqrt(1.0 - miss));
                const DVec normal = unit3(p - center);
                const double n_dot_v = std::clamp(dot3(normal, dir * -1.0), 1e-4, 1.0);
                const double got = ref::srgb_decode(pixel(image, x, y)[0] / 255.0) * 2.0;
                double want = 1.0;
                double tolerance = 0.03;
                if (mat.base_color.x < 1.0f)
                {
                    std::array<double, render::cpu::checks::SHARED_INPUTS> in{};
                    const double rough = std::max(static_cast<double>(mat.roughness), 0.03);
                    const double f0 = ref::f0_from_ior(dbl(mat.ior));
                    in = { 0.5,
                           0.5,
                           0.5,
                           dbl(mat.metallic),
                           rough,
                           f0,
                           f0,
                           f0,
                           1.0,
                           n_dot_v,
                           lut(n_dot_v, rough, 0),
                           lut(n_dot_v, rough, 1),
                           1.0,
                           1.0,
                           1.0,
                           PI,
                           PI,
                           PI,
                           1.0 };
                    want = ref::ibl_radiance(in)[0];
                    tolerance = 0.02;
                }
                if (std::abs(got - want) > (tolerance * want) + 0.006)
                {
                    ASSERT_FAIL(
                        "material " + std::to_string(m) + " at " + std::to_string(x) + "," + std::to_string(y) + ": " +
                        std::to_string(got) + " != " + std::to_string(want)
                    );
                }
                ++checked;
            }
        }
        ASSERT_TRUE(checked > 400);
    }
}

// Turning the environment by 90 degrees draws what turning the world, camera included, the other
// way does.
TEST(cpu_shading, environment_rotation)
{
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 64;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    scene.materials = { material({ 0.9f, 0.9f, 0.9f }, 1.0f, 0.3f), material({ 0.6f, 0.4f, 0.3f }, 0.0f, 0.7f) };
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    const auto quarter = static_cast<float>(PI / 2.0);
    const mat4 turn = rotation_y(quarter);
    const mat4 back = rotation_y(-quarter);
    const auto place = [](const mat4 &r, const vec3 &t)
    {
        const vec3 moved = { (r.m[0][0] * t.x) + (r.m[1][0] * t.y) + (r.m[2][0] * t.z),
                             (r.m[0][1] * t.x) + (r.m[1][1] * t.y) + (r.m[2][1] * t.z),
                             (r.m[0][2] * t.x) + (r.m[1][2] * t.y) + (r.m[2][2] * t.z) };
        return rows_of({ { { r.m[0][0], r.m[1][0], r.m[2][0], moved.x },
                           { r.m[0][1], r.m[1][1], r.m[2][1], moved.y },
                           { r.m[0][2], r.m[1][2], r.m[2][2], moved.z } } });
    };
    std::array<std::vector<uint8_t>, 2> images;
    for (size_t k = 0; k < 2; ++k)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.background = frame::Background::Environment;
        f.look.environment = 0;
        const mat4 world = k == 0 ? mat4::identity() : back;
        if (k == 0)
        {
            f.environment_rotation = turn;
        }
        else
        {
            f.view.view = turn;
            f.view.inverse_view = back;
        }
        add_draw(f, 0, 0, place(world, { -1.1f, 0.0f, -4.0f }));
        add_draw(f, 0, 1, place(world, { 1.1f, 0.0f, -4.0f }));
        f.lights.push_back(directional({ 0.0f, -1.0f, 0.0f }, 1.0f));
        if (k == 1)
        {
            const vec3 d = f.lights[0].direction;
            f.lights[0].direction = { (back.m[0][0] * d.x) + (back.m[1][0] * d.y) + (back.m[2][0] * d.z),
                                      (back.m[0][1] * d.x) + (back.m[1][1] * d.y) + (back.m[2][1] * d.z),
                                      (back.m[0][2] * d.x) + (back.m[1][2] * d.y) + (back.m[2][2] * d.z) };
        }
        images.at(k) = bytes_of(cpu->render(f));
    }
    const parity::DiffStats stats =
        parity::compare({ width, height, images[0].data() }, { width, height, images[1].data() }, nullptr);
    ASSERT_TRUE(parity::within(stats, parity::PARITY_LIMITS));
    ASSERT_TRUE(stats.p99 < 1.0);
}

// A checker with a distinct color per cell, drawn where level 2 is exact (four level-0 texels
// per pixel on both axes) and a quarter texel off its centers, against Vulkan's filtering of
// level 2 computed here.
TEST(cpu_shading, textures)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t frame_size = 128;
    // Level k has cells of 16 >> k texels; past level 4 the cells average away.
    const auto cell_color = [](uint32_t cx, uint32_t cy)
    {
        return Pixel{ static_cast<uint8_t>(cx * 16), static_cast<uint8_t>(cy * 16),
                      static_cast<uint8_t>(((cx + cy) % 2) * 255), 255 };
    };
    prep::PreparedImage checker = rgba8_image(
        size, 9,
        [&](uint32_t k, uint32_t x, uint32_t y)
        {
            const uint32_t cell = 16U >> std::min<uint32_t>(k, 4);
            return k <= 4 ? cell_color(x / cell, y / cell) : Pixel{ 128, 128, 128, 255 };
        }
    );
    prep::PreparedScene scene;
    // Pixel x has u = u0 + (x + 0.5) / 64: level 2's texel x + 0.25 on the default u0.
    constexpr float u0 = -0.5f + (0.25f / 64.0f);
    constexpr float v0 = -0.5f + (0.25f / 64.0f);
    scene.meshes.push_back(mesh_of(quad(-5.0f, 64.0f, { u0, v0 }, 1.0f / 64.0f)));
    scene.images.push_back(checker);
    // Every pixel minifies, so the min filter decides; a mag filter that differs must not leak in.
    constexpr std::array<std::pair<prep::Filter, prep::Filter>, 4> filters = {
        { { prep::Filter::Nearest, prep::Filter::Nearest },
          { prep::Filter::Linear, prep::Filter::Linear },
          { prep::Filter::Nearest, prep::Filter::Linear },
          { prep::Filter::Linear, prep::Filter::Nearest } }
    };
    for (const auto &[min_filter, mag_filter] : filters)
    {
        for (const prep::Wrap wrap : { prep::Wrap::Repeat, prep::Wrap::MirroredRepeat, prep::Wrap::ClampToEdge })
        {
            prep::Sampler s;
            s.min = s.mip = min_filter;
            s.mag = mag_filter;
            s.wrap_u = s.wrap_v = wrap;
            s.anisotropy = min_filter == prep::Filter::Nearest ? 1.0f : 8.0f;
            scene.samplers.push_back(s);
            scene.textures.push_back({ 0, static_cast<uint32_t>(scene.samplers.size() - 1) });
            prep::Material m = material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f);
            m.base_color_texture.texture = static_cast<uint32_t>(scene.textures.size() - 1);
            scene.materials.push_back(m);
        }
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    constexpr int64_t level_size = size >> 2;
    const auto texel = [&](int64_t i, int64_t j, prep::Wrap wrap)
    {
        const auto wrapped = [&](int64_t c)
        {
            switch (wrap)
            {
            case prep::Wrap::Repeat:
                return ((c % level_size) + level_size) % level_size;
            case prep::Wrap::MirroredRepeat:
            {
                const int64_t t = ((c % (2 * level_size)) + (2 * level_size)) % (2 * level_size);
                return t < level_size ? t : (2 * level_size) - 1 - t;
            }
            case prep::Wrap::ClampToEdge:
                break;
            }
            return std::clamp<int64_t>(c, 0, level_size - 1);
        };
        const Pixel p = cell_color(static_cast<uint32_t>(wrapped(i) / 4), static_cast<uint32_t>(wrapped(j) / 4));
        return DVec{ ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0), ref::srgb_decode(p[2] / 255.0) };
    };
    for (uint32_t m = 0; m < scene.materials.size(); ++m)
    {
        const prep::Sampler &s = scene.samplers[m];
        frame::FrameDesc f = frame_of(frame_size, frame_size, true, 64.0f);
        add_draw(f, 0, m, identity());
        f.lights.push_back(ambient(1.0f));
        const render::Image &image = cpu->render(f);
        for (uint32_t y = 0; y < frame_size; ++y)
        {
            for (uint32_t x = 0; x < frame_size; ++x)
            {
                const double s_coord = static_cast<double>(u0) + ((x + 0.5) / 64.0);
                const double t_coord = 1.0 - (static_cast<double>(v0) + ((frame_size - (y + 0.5)) / 64.0));
                DVec want{};
                if (s.min == prep::Filter::Nearest)
                {
                    want = texel(
                        static_cast<int64_t>(std::floor(s_coord * level_size)),
                        static_cast<int64_t>(std::floor(t_coord * level_size)), s.wrap_u
                    );
                }
                else
                {
                    const double fu = (s_coord * level_size) - 0.5;
                    const double fv = (t_coord * level_size) - 0.5;
                    const auto i = static_cast<int64_t>(std::floor(fu));
                    const auto j = static_cast<int64_t>(std::floor(fv));
                    const double a = fu - std::floor(fu);
                    const double b = fv - std::floor(fv);
                    want = (texel(i, j, s.wrap_u) * ((1.0 - a) * (1.0 - b))) +
                           (texel(i + 1, j, s.wrap_u) * (a * (1.0 - b))) +
                           (texel(i, j + 1, s.wrap_u) * ((1.0 - a) * b)) + (texel(i + 1, j + 1, s.wrap_u) * (a * b));
                }
                expect_display(
                    pixel(image, x, y), want, 1,
                    "material " + std::to_string(m) + " at " + std::to_string(x) + "," + std::to_string(y)
                );
            }
        }
    }
}

namespace
{
    // Coordinates for Probes::texture, one lane per entry.
    struct ProbeCoords
    {
        std::vector<float> s, t, ds_dx, dt_dx, ds_dy, dt_dy;

        void add(float s_coord, float t_coord, float rho_x, float rho_y)
        {
            s.push_back(s_coord);
            t.push_back(t_coord);
            ds_dx.push_back(rho_x);
            dt_dx.push_back(0.0f);
            ds_dy.push_back(0.0f);
            dt_dy.push_back(rho_y);
        }
    };

    // How far a bilinear sample of an RGBA8 image, whose four texels differ by at most `range`, may lie
    // from the exact one: coordinates round to 1/256 texel on both axes, linear texels split their rows
    // in 255ths, and weights and products round to 1/32767 (src/render/cpu/simd/texel.h).
    double filter_bound(double range, bool srgb)
    {
        return (range / 256.0) + (srgb ? 0.015 / 255.0 : range / 514.0) + (3.0 / 32767.0);
    }

    // RGB of every lane of `coords` through each runnable level's texture probe, which must agree
    // bit for bit.
    std::vector<DVec> probe_texture(const render::cpu::ShadeTexture &texture, bool srgb, const ProbeCoords &coords)
    {
        std::vector<std::array<std::vector<float>, 3>> results;
        for (const render::cpu::Kernels *k : render::cpu::available_kernels())
        {
            std::array<std::vector<float>, 3> out;
            for (std::vector<float> &o : out)
            {
                o.resize(coords.s.size());
            }
            render::cpu::checks::SharedArrays arrays;
            arrays.in = { coords.s.data(),     coords.t.data(),     coords.ds_dx.data(),
                          coords.dt_dx.data(), coords.ds_dy.data(), coords.dt_dy.data() };
            arrays.out = { out[0].data(), out[1].data(), out[2].data() };
            arrays.count = coords.s.size();
            render::cpu::checks::probes_at(*k).texture(texture, srgb, arrays);
            if (!results.empty())
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    ASSERT_TRUE(
                        std::memcmp(out.at(c).data(), results[0].at(c).data(), out.at(c).size() * sizeof(float)) == 0
                    );
                }
            }
            results.push_back(std::move(out));
        }
        std::vector<DVec> rgb;
        rgb.reserve(coords.s.size());
        for (size_t i = 0; i < coords.s.size(); ++i)
        {
            rgb.push_back({ dbl(results[0][0][i]), dbl(results[0][1][i]), dbl(results[0][2][i]) });
        }
        return rgb;
    }

    // Vulkan's wrap of integer texel coordinate `i` into [0, size).
    int64_t wrap_texel(int64_t i, int64_t size, prep::Wrap wrap)
    {
        switch (wrap)
        {
        case prep::Wrap::Repeat:
            return ((i % size) + size) % size;
        case prep::Wrap::MirroredRepeat:
        {
            const int64_t t = ((i % (2 * size)) + (2 * size)) % (2 * size);
            return t < size ? t : (2 * size) - 1 - t;
        }
        case prep::Wrap::ClampToEdge:
            break;
        }
        return std::clamp<int64_t>(i, 0, size - 1);
    }

    // A texture of `image` through `sampler`, as the CPU backend uploads it for a base color slot.
    // The shade scene samples the scene's image in place.
    struct UploadedTexture
    {
        prep::PreparedScene scene;
        render::cpu::ShadeScene shade;
        const render::cpu::ShadeTexture *texture = nullptr;
    };

    std::unique_ptr<UploadedTexture> upload_texture(const prep::PreparedImage &image, const prep::Sampler &sampler)
    {
        auto out = std::make_unique<UploadedTexture>();
        prep::PreparedScene &scene = out->scene;
        scene.images.push_back(image);
        scene.samplers.push_back(sampler);
        scene.textures.push_back({ 0, 0 });
        prep::Material m = material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f);
        m.base_color_texture.texture = 0;
        scene.materials.push_back(m);
        platform::ThreadPool pool(2);
        platform::Progress progress;
        out->shade.upload(scene, std::numeric_limits<uint64_t>::max(), pool, progress);
        out->texture = out->shade.programs().sizes().front().levels;
        return out;
    }
} // namespace

// Every wrap and filter, as sRGB color and as linear data, at taps on both sides of each edge of
// an 8 by 4 image, where the wrap splits a tap from its right neighbor or folds both onto one
// texel. Lanes that split and lanes that do not share a vector, so the paired read of a texel
// and its neighbor must fix up exactly the split ones. The weights are quarters, exact in float.
TEST(cpu_shading, texture_taps_follow_the_wrap)
{
    constexpr int64_t width = 8;
    constexpr int64_t height = 4;
    const auto texel = [](int64_t x, int64_t y)
    {
        return Pixel{ static_cast<uint8_t>((x * 32) + 8), static_cast<uint8_t>((y * 64) + 24),
                      static_cast<uint8_t>(((x * 37) + (y * 11) + 5) % 256), 255 };
    };
    prep::PreparedImage image;
    image.format = prep::TexelFormat::RGBA8;
    image.srgb = true;
    image.linear = true;
    image.levels.push_back({ width, height, 0 });
    for (int64_t y = 0; y < height; ++y)
    {
        for (int64_t x = 0; x < width; ++x)
        {
            const Pixel p = texel(x, y);
            image.texels.insert(image.texels.end(), p.begin(), p.end());
        }
    }
    image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
    // Zero derivatives magnify, so the mag filter decides.
    const auto coords_for = [](int64_t size, bool linear)
    {
        std::vector<float> out;
        for (const int64_t i :
             { int64_t{ -2 }, int64_t{ -1 }, int64_t{ 0 }, int64_t{ 1 }, size - 2, size - 1, size, size + 1 })
        {
            for (const double frac : { 0.25, 0.75 })
            {
                out.push_back(static_cast<float>(
                    (static_cast<double>(i) + frac + (linear ? 0.5 : 0.0)) / static_cast<double>(size)
                ));
            }
        }
        return out;
    };
    for (const prep::Filter filter : { prep::Filter::Nearest, prep::Filter::Linear })
    {
        const bool linear = filter == prep::Filter::Linear;
        ProbeCoords coords;
        for (const float t : coords_for(height, linear))
        {
            for (const float s : coords_for(width, linear))
            {
                coords.add(s, t, 0.0f, 0.0f);
            }
        }
        for (const prep::Wrap wrap_u : { prep::Wrap::Repeat, prep::Wrap::MirroredRepeat, prep::Wrap::ClampToEdge })
        {
            for (const prep::Wrap wrap_v : { prep::Wrap::Repeat, prep::Wrap::ClampToEdge })
            {
                prep::Sampler sampler;
                sampler.mag = sampler.min = sampler.mip = filter;
                sampler.wrap_u = wrap_u;
                sampler.wrap_v = wrap_v;
                const std::unique_ptr<UploadedTexture> up = upload_texture(image, sampler);
                for (const bool srgb : { false, true })
                {
                    const std::vector<DVec> got = probe_texture(*up->texture, srgb, coords);
                    const auto value = [&](int64_t i, int64_t j)
                    {
                        const Pixel p = texel(wrap_texel(i, width, wrap_u), wrap_texel(j, height, wrap_v));
                        DVec v{ p[0] / 255.0, p[1] / 255.0, p[2] / 255.0 };
                        if (srgb)
                        {
                            v = { ref::srgb_decode(v[0]), ref::srgb_decode(v[1]), ref::srgb_decode(v[2]) };
                        }
                        return v;
                    };
                    for (size_t n = 0; n < got.size(); ++n)
                    {
                        const double u = (dbl(coords.s[n]) * width) - (linear ? 0.5 : 0.0);
                        const double v = (dbl(coords.t[n]) * height) - (linear ? 0.5 : 0.0);
                        const auto i = static_cast<int64_t>(std::floor(u));
                        const auto j = static_cast<int64_t>(std::floor(v));
                        const double a = linear ? u - std::floor(u) : 0.0;
                        const double b = linear ? v - std::floor(v) : 0.0;
                        const DVec want = (value(i, j) * ((1.0 - a) * (1.0 - b))) +
                                          (value(i + 1, j) * (a * (1.0 - b))) + (value(i, j + 1) * ((1.0 - a) * b)) +
                                          (value(i + 1, j + 1) * (a * b));
                        for (size_t c = 0; c < 3; ++c)
                        {
                            const double left = value(i, j).at(c);
                            const double right = value(i + 1, j).at(c);
                            const double below = value(i, j + 1).at(c);
                            const double across = value(i + 1, j + 1).at(c);
                            const auto [low, high] = std::minmax({ left, right, below, across });
                            if (std::abs(got[n].at(c) - want.at(c)) > filter_bound(linear ? high - low : 0.0, srgb))
                            {
                                ASSERT_FAIL(
                                    "lane " + std::to_string(n) + " channel " + std::to_string(c) + ": " +
                                    std::to_string(got[n].at(c)) + " for " + std::to_string(want.at(c))
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// An sRGB texture whose five levels hold unrelated content, sampled trilinearly between levels
// and at the 1 by 1 level, whose only texel is the last of the image: each level read keeps its
// own texels, edges included, and blends by the fraction of the level of detail.
TEST(cpu_shading, texture_levels_keep_their_texels)
{
    constexpr uint32_t size = 16;
    constexpr uint32_t levels = 5;
    const auto texel = [](uint32_t k, uint32_t x, uint32_t y)
    {
        return Pixel{ static_cast<uint8_t>(((x * 29) + (y * 13) + (k * 61) + 3) % 256),
                      static_cast<uint8_t>(((x * 7) + (k * 101) + 40) % 256),
                      static_cast<uint8_t>(((y * 53) + (k * 17) + 90) % 256), 255 };
    };
    prep::Sampler sampler;
    sampler.wrap_u = prep::Wrap::Repeat;
    sampler.wrap_v = prep::Wrap::MirroredRepeat;
    const std::unique_ptr<UploadedTexture> up = upload_texture(rgba8_image(size, levels, texel), sampler);
    ASSERT_EQ(up->texture->level_count, static_cast<int32_t>(levels));
    // Isotropic footprints of 2^lambda level-0 texels; past the last level the lod clamps to it.
    constexpr std::array<double, 5> lambdas = { 0.5, 1.5, 2.25, 3.5, 4.5 };
    const std::array<float, 6> positions = { 0.01f, 0.2f, 0.5f, 0.77f, 0.99f, 0.0f };
    ProbeCoords coords;
    for (const double lambda : lambdas)
    {
        const auto rho = static_cast<float>(std::exp2(lambda) / size);
        for (const float t : positions)
        {
            for (const float s : positions)
            {
                coords.add(s, t, rho, rho);
            }
        }
    }
    const std::vector<DVec> got = probe_texture(*up->texture, true, coords);
    const auto bilinear = [&](uint32_t k, double s, double t)
    {
        const uint32_t n = size >> k;
        const double u = (s * n) - 0.5;
        const double v = (t * n) - 0.5;
        const auto i = static_cast<int64_t>(std::floor(u));
        const auto j = static_cast<int64_t>(std::floor(v));
        const double a = u - std::floor(u);
        const double b = v - std::floor(v);
        const auto value = [&](int64_t x, int64_t y)
        {
            const Pixel p = texel(
                k, static_cast<uint32_t>(wrap_texel(x, n, sampler.wrap_u)),
                static_cast<uint32_t>(wrap_texel(y, n, sampler.wrap_v))
            );
            return DVec{ ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0),
                         ref::srgb_decode(p[2] / 255.0) };
        };
        return (value(i, j) * ((1.0 - a) * (1.0 - b))) + (value(i + 1, j) * (a * (1.0 - b))) +
               (value(i, j + 1) * ((1.0 - a) * b)) + (value(i + 1, j + 1) * (a * b));
    };
    for (size_t n = 0; n < got.size(); ++n)
    {
        const double d = std::min(std::log2(dbl(coords.ds_dx[n]) * size), static_cast<double>(levels - 1));
        const auto fine = static_cast<uint32_t>(std::floor(d));
        const uint32_t coarse = std::min(fine + 1, levels - 1);
        const double delta = d - std::floor(d);
        const double s = dbl(coords.s[n]);
        const double t = dbl(coords.t[n]);
        const DVec want = (bilinear(fine, s, t) * (1.0 - delta)) + (bilinear(coarse, s, t) * delta);
        for (size_t c = 0; c < 3; ++c)
        {
            if (std::abs(got[n].at(c) - want.at(c)) > 2.0 * filter_bound(1.0, true))
            {
                ASSERT_FAIL(
                    "lane " + std::to_string(n) + " channel " + std::to_string(c) + ": " +
                    std::to_string(got[n].at(c)) + " for " + std::to_string(want.at(c))
                );
            }
        }
    }
}

// The last texel of an image is read in a pair with the word after it, under every wrap. The
// levels take 16 bytes, a whole number of the 8-byte granules ASan tracks, so the sanitizer build
// fails here when the tail is missing; the baseline level reads each texel through the pointer.
TEST(cpu_shading, last_texel_read_stays_in_the_image)
{
    prep::PreparedImage image;
    image.format = prep::TexelFormat::RGBA8;
    image.linear = true;
    prep::lay_out_levels(image, 3, 1);
    ASSERT_EQ(image.texels.size(), size_t{ 16 } + prep::RGBA8_TAIL_BYTES);
    const std::array<Pixel, 4> texels = { Pixel{ 10, 20, 30, 255 }, Pixel{ 40, 50, 60, 255 }, Pixel{ 70, 80, 90, 255 },
                                          Pixel{ 100, 110, 120, 255 } };
    std::memcpy(image.texels.data(), texels.data(), sizeof(texels));
    const auto value = [](const Pixel &p) { return DVec{ p[0] / 255.0, p[1] / 255.0, p[2] / 255.0 }; };
    for (const prep::Filter filter : { prep::Filter::Nearest, prep::Filter::Linear })
    {
        for (const prep::Wrap wrap : { prep::Wrap::Repeat, prep::Wrap::MirroredRepeat, prep::Wrap::ClampToEdge })
        {
            prep::Sampler sampler;
            sampler.mag = sampler.min = sampler.mip = filter;
            sampler.wrap_u = sampler.wrap_v = wrap;
            sampler.anisotropy = 1.0f;
            const std::unique_ptr<UploadedTexture> up = upload_texture(image, sampler);
            // Magnified near the right edge of level 0, then a footprint of three texels, which
            // clamps to level 1, the image's last texel.
            ProbeCoords coords;
            coords.add(0.99f, 0.5f, 0.0f, 0.0f);
            coords.add(0.5f, 0.5f, 1.0f, 1.0f);
            const std::vector<DVec> got = probe_texture(*up->texture, false, coords);
            const double u = (dbl(coords.s[0]) * 3.0) - (filter == prep::Filter::Linear ? 0.5 : 0.0);
            const double a = filter == prep::Filter::Linear ? u - std::floor(u) : 0.0;
            const auto i = static_cast<int64_t>(std::floor(u));
            const std::array<DVec, 2> want = {
                (value(texels.at(static_cast<size_t>(wrap_texel(i, 3, wrap)))) * (1.0 - a)) +
                    (value(texels.at(static_cast<size_t>(wrap_texel(i + 1, 3, wrap)))) * a),
                value(texels[3]),
            };
            for (size_t n = 0; n < want.size(); ++n)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    ASSERT_NEAR(got[n].at(c), want.at(n).at(c), filter_bound(90.0 / 255.0, false));
                }
            }
        }
    }
}

// An instance with a non-uniform scale and a mirrored one shade as the same geometry transformed
// beforehand: the cofactor carries the normals and the winding needs no second flip.
TEST(cpu_shading, normal_matrix)
{
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 72;
    const std::array<std::array<float, 4>, 3> stretched = {
        { { 1.6f, 0.3f, 0.0f, 0.2f }, { 0.0f, 0.6f, 0.2f, 0.1f }, { 0.4f, 0.0f, 1.0f, -4.0f } }
    };
    const std::array<std::array<float, 4>, 3> mirrored = {
        { { -1.0f, 0.0f, 0.0f, -0.3f }, { 0.0f, 0.9f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.1f, -3.5f } }
    };
    const prep::PreparedPrimitive base = sphere(32, 64);
    const auto transformed = [&](const std::array<std::array<float, 4>, 3> &m)
    {
        prep::PreparedPrimitive p = base;
        const auto apply = [&](const vec3 &v, float w)
        {
            return vec3{ (m[0][0] * v.x) + (m[0][1] * v.y) + (m[0][2] * v.z) + (m[0][3] * w),
                         (m[1][0] * v.x) + (m[1][1] * v.y) + (m[1][2] * v.z) + (m[1][3] * w),
                         (m[2][0] * v.x) + (m[2][1] * v.y) + (m[2][2] * v.z) + (m[2][3] * w) };
        };
        const vec3 a = { m[0][0], m[1][0], m[2][0] };
        const vec3 b = { m[0][1], m[1][1], m[2][1] };
        const vec3 c = { m[0][2], m[1][2], m[2][2] };
        const vec3 ca = cross(b, c);
        const vec3 cb = cross(c, a);
        const vec3 cc = cross(a, b);
        const float det = dot(a, ca);
        for (size_t i = 0; i < p.positions.size(); ++i)
        {
            p.positions[i] = apply(p.positions[i], 1.0f);
            const vec3 n = base.normals[i];
            // The inverse transpose, with the determinant's sign so normals stay outward.
            const vec3 t = ((ca * n.x) + (cb * n.y) + (cc * n.z)) * (det < 0.0f ? -1.0f : 1.0f);
            p.normals[i] = t * (1.0f / std::sqrt(dot(t, t)));
        }
        if (det < 0.0f)
        {
            for (size_t i = 0; i < p.indices.size(); i += 3)
            {
                std::swap(p.indices[i + 1], p.indices[i + 2]);
            }
        }
        return p;
    };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(base));
    scene.meshes.push_back(mesh_of(transformed(stretched)));
    scene.meshes.push_back(mesh_of(transformed(mirrored)));
    scene.materials = { material({ 0.8f, 0.5f, 0.3f }, 0.0f, 0.4f) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto lit = [](frame::FrameDesc &f)
    {
        f.lights.push_back(directional({ 0.4f, -0.6f, -0.7f }, 2.0f));
        frame::Light point;
        point.position = { -2.0f, 1.0f, -1.0f };
        point.radiance = { 8.0f, 8.0f, 8.0f };
        point.range = std::numeric_limits<float>::infinity();
        f.lights.push_back(point);
    };
    for (size_t k = 0; k < 2; ++k)
    {
        frame::FrameDesc instanced = frame_of(width, height);
        add_draw(instanced, 0, 0, rows_of(k == 0 ? stretched : mirrored), k == 1);
        lit(instanced);
        frame::FrameDesc baked = frame_of(width, height);
        add_draw(baked, static_cast<uint32_t>(k + 1), 0, identity());
        lit(baked);
        const std::vector<uint8_t> a = bytes_of(cpu->render(instanced));
        const std::vector<uint8_t> b = bytes_of(cpu->render(baked));
        const parity::DiffStats stats =
            parity::compare({ width, height, a.data() }, { width, height, b.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                "case " + std::to_string(k) + ": mean " + std::to_string(stats.mean) + ", p99 " +
                std::to_string(stats.p99) + ", share " + std::to_string(stats.share)
            );
        }
    }
}

// Every tone mapper at exposures -2 and +2 on an emissive plane over each background, against
// the shared formulas and the background's definitions in double.
TEST(cpu_shading, post)
{
    constexpr uint32_t width = 40;
    constexpr uint32_t height = 24;
    prep::PreparedScene scene;
    // Covers the left half of the view at depth 3.
    prep::PreparedPrimitive left = quad(-3.0f, 2.0f);
    for (vec3 &p : left.positions)
    {
        p.x -= 2.0f;
    }
    scene.meshes.push_back(mesh_of(left));
    const vec3 emission = { 0.3f, 1.2f, 3.5f };
    scene.materials = { glow(emission) };
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    render::cpu::ConvertedEnvironment converted = render::cpu::convert_environment(scene.environments[0], nullptr);
    const render::cpu::ShadeEnvironment &env = converted.view;

    const auto tonemap = [](frame::ToneMapper mapper, const DVec &c)
    {
        switch (mapper)
        {
        case frame::ToneMapper::KhronosNeutral:
            return ref::khronos_neutral(c);
        case frame::ToneMapper::Agx:
            return ref::agx(c);
        case frame::ToneMapper::Aces:
            return ref::aces(c);
        case frame::ToneMapper::None:
            break;
        }
        return DVec{ clamp01(c[0]), clamp01(c[1]), clamp01(c[2]) };
    };
    // prep::sample_equirect in double over the prepared texels the backend samples in place.
    const std::vector<uint8_t> &sky_texels = scene.environments[0].background.texels;
    const auto sky_at = [&](const DVec &d)
    {
        const DVec n = unit3(d);
        const double u = 0.5 + (std::atan2(n[2], n[0]) / (2.0 * PI));
        const double v = std::acos(std::clamp(n[1], -1.0, 1.0)) / PI;
        const double fx = (u * env.equirect_width) - 0.5;
        const double fy = (v * env.equirect_height) - 0.5;
        const auto x0 = static_cast<int64_t>(std::floor(fx));
        const auto y0 = static_cast<int64_t>(std::floor(fy));
        const double ax = fx - std::floor(fx);
        const double ay = fy - std::floor(fy);
        const auto at = [&](int64_t x, int64_t y)
        {
            x = ((x % env.equirect_width) + env.equirect_width) % env.equirect_width;
            y = std::clamp<int64_t>(y, 0, env.equirect_height - 1);
            std::array<uint16_t, 3> half{};
            std::memcpy(half.data(), sky_texels.data() + (((y * env.equirect_width) + x) * 8), sizeof(half));
            return DVec{ dbl(prep::half_to_float(half[0])), dbl(prep::half_to_float(half[1])),
                         dbl(prep::half_to_float(half[2])) };
        };
        const DVec top = (at(x0, y0) * (1.0 - ax)) + (at(x0 + 1, y0) * ax);
        const DVec bottom = (at(x0, y0 + 1) * (1.0 - ax)) + (at(x0 + 1, y0 + 1) * ax);
        return (top * (1.0 - ay)) + (bottom * ay);
    };

    const vec3 top = { 0.2f, 0.4f, 0.8f };
    const vec3 bottom = { 0.9f, 0.55f, 0.05f };
    for (const frame::ToneMapper mapper : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::Agx,
                                            frame::ToneMapper::Aces, frame::ToneMapper::None })
    {
        for (const float exposure : { -2.0f, 2.0f })
        {
            for (const frame::Background background :
                 { frame::Background::Color, frame::Background::Gradient, frame::Background::Environment })
            {
                for (const bool transparent : { false, true })
                {
                    if (transparent && background != frame::Background::Color)
                    {
                        continue;
                    }
                    frame::FrameDesc f = frame_of(width, height);
                    f.look.tone_mapper = mapper;
                    f.look.exposure = exposure;
                    f.look.background = background;
                    f.look.background_colors = { top, bottom };
                    f.look.transparent_background = transparent;
                    // The environment lights the plane too, so only its background frames use it,
                    // and they check only the background.
                    const bool sky_frame = background == frame::Background::Environment;
                    f.look.environment = sky_frame ? 0 : 99;
                    f.look.environment_intensity = 1.5f;
                    add_draw(f, 0, 0, identity());
                    const render::Image &image = cpu->render(f);
                    ASSERT_EQ(image.has_alpha, transparent);
                    const double scale = std::exp2(static_cast<double>(exposure));
                    const DVec covered = tonemap(mapper, wide(emission) * scale);
                    for (uint32_t y = 0; y < height; ++y)
                    {
                        for (uint32_t x = 0; x < width; ++x)
                        {
                            const Pixel got = pixel(image, x, y);
                            const std::string where = "mapper " + std::to_string(static_cast<int>(mapper)) + " ev " +
                                                      std::to_string(exposure) + " background " +
                                                      std::to_string(static_cast<int>(background)) + " at " +
                                                      std::to_string(x) + "," + std::to_string(y);
                            // The plane's right edge sits at pixel column 20 exactly.
                            if (x == width / 2 || x + 1 == width / 2)
                            {
                                continue;
                            }
                            if (x < width / 2)
                            {
                                if (!sky_frame)
                                {
                                    expect_display(got, covered, 1, where);
                                }
                                continue;
                            }
                            if (transparent)
                            {
                                ASSERT_TRUE(got == (Pixel{ 0, 0, 0, 0 }));
                                continue;
                            }
                            DVec want{};
                            switch (background)
                            {
                            case frame::Background::Color:
                                want = { ref::srgb_decode(dbl(top.x)), ref::srgb_decode(dbl(top.y)),
                                         ref::srgb_decode(dbl(top.z)) };
                                break;
                            case frame::Background::Gradient:
                            {
                                const double t = (y + 0.5) / height;
                                const DVec mixed = wide(top) + ((wide(bottom) - wide(top)) * t);
                                want = { ref::srgb_decode(mixed[0]), ref::srgb_decode(mixed[1]),
                                         ref::srgb_decode(mixed[2]) };
                                break;
                            }
                            case frame::Background::Environment:
                                want = tonemap(mapper, sky_at(ray_of(width, height, x, y)) * (scale * 1.5));
                                break;
                            }
                            expect_display(got, want, 1, where);
                        }
                    }
                }
            }
        }
    }
}

namespace
{
    // clamp as the shared math writes it, which takes NaN to 0.
    float shared_saturate(float x)
    {
        const float low = x > 0.0f ? x : 0.0f;
        return low < 1.0f ? low : 1.0f;
    }

    // floor(srgb_encode(saturate(x)) * 255 + 0.5) through the level's scalar shared math.
    std::vector<int> shared_codes(const render::cpu::Kernels &k, const std::vector<float> &display)
    {
        std::vector<float> clamped(display.size());
        std::ranges::transform(display, clamped.begin(), shared_saturate);
        std::vector<float> encoded(display.size());
        render::cpu::checks::SharedArrays arrays;
        arrays.in[0] = clamped.data();
        arrays.out[0] = encoded.data();
        arrays.count = display.size();
        render::cpu::checks::probes_at(k).shared_scalar(render::cpu::checks::SharedFn::SrgbEncode, arrays);
        std::vector<int> codes(display.size());
        std::ranges::transform(
            encoded, codes.begin(), [](float e) { return static_cast<int>(std::floor((e * 255.0f) + 0.5f)); }
        );
        return codes;
    }

    // The RGBA8 pixels, row-major, of one tile composited from covered pixels of radiance `rgb`
    // (TILE_PIXELS values per channel) over a black background at exposure 1.
    std::vector<uint8_t>
    composite_of(const render::cpu::Kernels &k, frame::ToneMapper mapper, const std::array<std::vector<float>, 3> &rgb)
    {
        constexpr uint32_t size = render::cpu::TILE_SIZE;
        constexpr size_t pixels = render::cpu::TILE_PIXELS;
        std::vector<int32_t> table(render::cpu::ENCODE_BUCKETS);
        k.fill_encode_table(table.data());
        std::vector<float> planes(pixels * 4, 0.0f);
        for (size_t c = 0; c < 3; ++c)
        {
            std::ranges::copy(rgb.at(c), planes.begin() + static_cast<ptrdiff_t>(c * pixels));
        }
        std::vector<uint32_t> instance(pixels, 0);
        std::vector<uint8_t> image(pixels * 4);
        render::cpu::FrameInputs f;
        f.display.background.mode = render::BackgroundMode::Color;
        f.display.background.tone_mapper = mapper;
        f.view.width = size;
        f.view.height = size;
        f.output.width = size;
        f.output.height = size;
        f.output.pixels = image.data();
        f.output.stride = size_t{ size } * 4;
        f.output.encode_table = table.data();
        const render::cpu::TileJob tile{ .instance = instance.data() };
        const render::cpu::TilePlanes radiance = render::cpu::checks::gray_planes(planes.data());
        k.composite_tile(f, tile, radiance);
        return image;
    }
} // namespace

// The composite's table encode gives every pixel the code of the level's own shared encode,
// floor(srgb_encode(saturate(x)) * 255 + 0.5): at each code boundary and the floats around it,
// on an even sweep of [0, 1], and on inputs saturate clamps. Covered pixels without tone mapping
// encode their radiance directly.
TEST(cpu_shading, encode_table_matches_shared_encode)
{
    using render::cpu::Kernels;
    const auto next_up = [](float x, int32_t steps) { return std::bit_cast<float>(std::bit_cast<int32_t>(x) + steps); };

    std::vector<float> values;
    constexpr int32_t sweep = 1 << 20;
    for (int32_t i = 0; i <= sweep; ++i)
    {
        values.push_back(static_cast<float>(i) / static_cast<float>(sweep));
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    for (const float x : { -0.0f, -1e-30f, -0.5f, -inf, 1.0f, next_up(1.0f, 1), 1.5f, 65504.0f, inf,
                           std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::denorm_min(), 1e-30f, 0x1p-13f, next_up(0x1p-13f, -1) })
    {
        values.push_back(x);
    }

    for (const Kernels *k : render::cpu::available_kernels())
    {
        // The lowest float of each code by bisection on the bit pattern, and two floats either side.
        std::vector<float> cases = values;
        for (int code = 1; code <= 255; ++code)
        {
            int32_t below = 0;
            auto above = std::bit_cast<int32_t>(1.0f);
            while (above - below > 1)
            {
                const int32_t middle = below + ((above - below) / 2);
                (shared_codes(*k, { std::bit_cast<float>(middle) })[0] >= code ? above : below) = middle;
            }
            for (int32_t step = -2; step <= 2; ++step)
            {
                cases.push_back(std::bit_cast<float>(above + step));
            }
        }
        const std::vector<int> want = shared_codes(*k, cases);

        constexpr size_t pixels = render::cpu::TILE_PIXELS;
        for (size_t first = 0; first < cases.size(); first += pixels * 3)
        {
            const size_t count = std::min(pixels * 3, cases.size() - first);
            std::array<std::vector<float>, 3> rgb;
            for (size_t c = 0; c < 3; ++c)
            {
                rgb.at(c).assign(pixels, 0.0f);
            }
            for (size_t i = 0; i < count; ++i)
            {
                rgb.at(i / pixels)[i % pixels] = cases[first + i];
            }
            const std::vector<uint8_t> image = composite_of(*k, frame::ToneMapper::None, rgb);
            for (size_t i = 0; i < count; ++i)
            {
                const int got = image[((i % pixels) * 4) + (i / pixels)];
                if (got != want[first + i])
                {
                    std::fprintf(
                        stderr, "%s: %a encodes to %d, want %d\n", std::string(render::cpu::level_name(*k)).c_str(),
                        static_cast<double>(cases[first + i]), got, want[first + i]
                    );
                }
                ASSERT_EQ(got, want[first + i]);
            }
        }
    }
}

// The composite's Khronos neutral tone mapping returns early for runs of eight pixels whose peaks
// all stay below the compression start; each pixel still takes the shared formula's code. Runs
// hold dark pixels only, bright ones only, a mix, peaks all just above the start, and peaks a few
// floats either side of it.
TEST(cpu_shading, composite_tone_maps_as_the_shared_formula)
{
    using render::cpu::Kernels;
    constexpr size_t pixels = render::cpu::TILE_PIXELS;
    std::array<std::vector<float>, 3> rgb;
    for (size_t c = 0; c < 3; ++c)
    {
        rgb.at(c).resize(pixels);
    }
    uint32_t state = 12345;
    const auto random = [&state](float low, float high)
    {
        state = (state * 1664525U) + 1013904223U;
        return low + ((high - low) * static_cast<float>(state >> 8U) / 16777216.0f);
    };
    // The offset is 0.04 above x = 0.08, so a gray of 0.8 peaks at the 0.76 start.
    const float start_gray = 0.8f;
    for (size_t run = 0; run < pixels / 8; ++run)
    {
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const size_t i = (run * 8) + lane;
            for (size_t c = 0; c < 3; ++c)
            {
                switch (run % 5)
                {
                case 0:
                    rgb.at(c)[i] = random(0.0f, 0.75f);
                    break;
                case 1:
                    rgb.at(c)[i] = random(0.85f, 8.0f);
                    break;
                case 2:
                    rgb.at(c)[i] = lane == 5 ? random(0.85f, 8.0f) : random(0.0f, 0.5f);
                    break;
                case 3:
                    rgb.at(c)[i] = random(0.801f, 0.839f);
                    break;
                default:
                    rgb.at(c)[i] = std::bit_cast<float>(
                        std::bit_cast<int32_t>(start_gray) + static_cast<int32_t>(lane) - 4 + static_cast<int32_t>(c)
                    );
                    break;
                }
            }
        }
    }

    for (const Kernels *k : render::cpu::available_kernels())
    {
        std::array<std::vector<float>, 3> mapped;
        render::cpu::checks::SharedArrays arrays;
        for (size_t c = 0; c < 3; ++c)
        {
            mapped.at(c).resize(pixels);
            arrays.in.at(c) = rgb.at(c).data();
            arrays.out.at(c) = mapped.at(c).data();
        }
        arrays.count = pixels;
        render::cpu::checks::probes_at(*k).shared_scalar(render::cpu::checks::SharedFn::TonemapKhronosNeutral, arrays);
        const std::vector<uint8_t> image = composite_of(*k, frame::ToneMapper::KhronosNeutral, rgb);
        for (size_t c = 0; c < 3; ++c)
        {
            const std::vector<int> want = shared_codes(*k, mapped.at(c));
            for (size_t i = 0; i < pixels; ++i)
            {
                ASSERT_EQ(static_cast<int>(image[(i * 4) + c]), want[i]);
            }
        }
    }
}

// The same frame twice, and after a larger one: nothing carries over between frames.
TEST(cpu_shading, determinism)
{
    const prep::PreparedScene scene = busy_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> first = bytes_of(cpu->render(busy_frame(160, 96)));
    ASSERT_TRUE(bytes_of(cpu->render(busy_frame(160, 96))) == first);
    static_cast<void>(cpu->render(busy_frame(301, 203)));
    ASSERT_TRUE(bytes_of(cpu->render(busy_frame(160, 96))) == first);
}

// Tiles go to threads in any split, and the baseline level draws the best one's bytes.
TEST(cpu_shading, threads_and_levels)
{
    const prep::PreparedScene scene = busy_scene();
    const frame::FrameDesc f = busy_frame(211, 137);
    std::vector<uint8_t> reference;
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        const std::vector<uint8_t> image = bytes_of(cpu->render(f));
        if (reference.empty())
        {
            reference = image;
        }
        ASSERT_TRUE(image == reference);
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
    upload(*baseline, scene);
    const std::vector<uint8_t> low = bytes_of(baseline->render(f));
    ASSERT_TRUE(low == reference);
}

// A pixel's color depends only on its own triangle: adding a triangle with another material next
// to it, inside the same runs of eight pixels, changes none of its pixels.
TEST(cpu_shading, neighbors_do_not_matter)
{
    constexpr uint32_t width = 70; // the quads meet at pixel 35, inside a run
    constexpr uint32_t height = 48;
    prep::PreparedScene scene;
    prep::PreparedPrimitive halves;
    halves.positions = { { -3.0f, -3.0f, -3.0f }, { 0.0f, -3.0f, -3.0f }, { 0.0f, 3.0f, -3.0f },
                         { -3.0f, 3.0f, -3.0f },  { 3.0f, -3.0f, -3.0f }, { 3.0f, 3.0f, -3.0f } };
    halves.normals.assign(halves.positions.size(), vec3{ 0.0f, 0.0f, 1.0f });
    halves.indices = { 0, 1, 2, 0, 2, 3 };
    prep::PreparedPrimitive right = halves;
    right.indices = { 1, 4, 5, 1, 5, 2 };
    scene.meshes.push_back(mesh_of(halves));
    scene.meshes.push_back(mesh_of(right));
    scene.materials = { material({ 0.7f, 0.3f, 0.2f }, 0.0f, 0.5f), material({ 0.2f, 0.9f, 0.9f }, 1.0f, 0.2f) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc alone = frame_of(width, height);
    add_draw(alone, 0, 0, identity());
    alone.lights.push_back(directional({ 0.2f, -0.3f, -1.0f }, 2.0f));
    frame::FrameDesc both = alone;
    add_draw(both, 1, 1, identity());
    const std::vector<uint8_t> a = bytes_of(cpu->render(alone));
    const std::vector<uint8_t> b = bytes_of(cpu->render(both));
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x + 1 < width / 2; ++x)
        {
            const size_t at = ((size_t{ y } * width) + x) * 4;
            ASSERT_TRUE(std::equal(
                a.begin() + static_cast<ptrdiff_t>(at), a.begin() + static_cast<ptrdiff_t>(at + 4),
                b.begin() + static_cast<ptrdiff_t>(at)
            ));
        }
    }
}

// The background's equirect mapping in the kernels, polynomial atan2 included, against double
// atan2 over directions of every octant, the axes and the poles. The bound is the one
// texture/environment.h states.
TEST(cpu_shading, equirect_mapping_accuracy)
{
    constexpr double bound = 2e-7;
    const render::cpu::Kernels &kernels = **render::cpu::select_kernels(render::CpuIsa::Best);
    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;
    const auto add = [&](double x, double y, double z)
    {
        xs.push_back(static_cast<float>(x));
        ys.push_back(static_cast<float>(y));
        zs.push_back(static_cast<float>(z));
    };
    for (const DVec &d : { DVec{ 1, 0, 0 }, DVec{ -1, 0, 0 }, DVec{ 0, 1, 0 }, DVec{ 0, -1, 0 }, DVec{ 0, 0, 1 },
                           DVec{ 0, 0, -1 }, DVec{ 1, 1, 1 }, DVec{ -1, 1e-30, 0 }, DVec{ 1e-30, -1, 1e-30 } })
    {
        add(d[0], d[1], d[2]);
    }
    uint64_t state = 12345;
    const auto next = [&state]()
    {
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        return static_cast<double>(state >> 11U) / 9007199254740992.0;
    };
    for (size_t i = 0; i < 200000; ++i)
    {
        const double y = (2.0 * next()) - 1.0;
        const double phi = 2.0 * PI * next();
        const double r = std::sqrt(1.0 - (y * y));
        add(r * std::cos(phi), y, r * std::sin(phi));
    }
    std::vector<float> u(xs.size());
    std::vector<float> v(xs.size());
    render::cpu::checks::SharedArrays arrays;
    arrays.in[0] = xs.data();
    arrays.in[1] = ys.data();
    arrays.in[2] = zs.data();
    arrays.out[0] = u.data();
    arrays.out[1] = v.data();
    arrays.count = xs.size();
    render::cpu::checks::probes_at(kernels).environment(
        render::cpu::ShadeEnvironment{}, render::cpu::checks::EnvironmentProbe::EquirectUv, arrays
    );
    double worst = 0.0;
    for (size_t i = 0; i < xs.size(); ++i)
    {
        const double x = dbl(xs[i]);
        const double y = dbl(ys[i]);
        const double z = dbl(zs[i]);
        const double want_u = 0.5 + (std::atan2(z, x) / (2.0 * PI));
        const double want_v = std::atan2(std::sqrt((x * x) + (z * z)), y) / PI;
        const double du = std::abs(dbl(u[i]) - want_u);
        // u = 0 and u = 1 are the same column.
        worst = std::max({ worst, std::min(du, 1.0 - du), std::abs(dbl(v[i]) - want_v) });
    }
    if (worst > bound)
    {
        ASSERT_FAIL("worst error " + std::to_string(worst));
    }
}

// Faces of six distinct constant colors, sampled just either side of every edge and at every
// corner at levels 0 and 5: the reads agree across each edge, and the three faces of a corner
// agree there, as seamless cube sampling requires.
TEST(cpu_shading, cube_seams)
{
    prep::Environment source;
    source.specular.format = prep::TexelFormat::RGBA16F;
    source.specular.layers = 6;
    const std::array<vec3, 6> faces = { vec3{ 1.0f, 0.0f, 0.0f }, vec3{ 0.0f, 1.0f, 0.0f }, vec3{ 0.0f, 0.0f, 1.0f },
                                        vec3{ 1.0f, 1.0f, 0.0f }, vec3{ 0.0f, 1.0f, 1.0f }, vec3{ 1.0f, 0.0f, 1.0f } };
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t s = 32U >> k;
        source.specular.levels.push_back({ s, s, source.specular.texels.size() });
        for (uint32_t face = 0; face < 6; ++face)
        {
            for (uint32_t i = 0; i < s * s; ++i)
            {
                const vec3 &c = faces.at(face);
                const std::array<uint16_t, 4> half = { prep::float_to_half(c.x), prep::float_to_half(c.y),
                                                       prep::float_to_half(c.z), prep::float_to_half(1.0f) };
                source.specular.texels.resize(source.specular.texels.size() + sizeof(half));
                std::memcpy(
                    source.specular.texels.data() + source.specular.texels.size() - sizeof(half), half.data(),
                    sizeof(half)
                );
            }
        }
    }
    render::cpu::ConvertedEnvironment env = render::cpu::convert_environment(source, nullptr);
    ASSERT_EQ(env.view.cube_levels, 6);
    const render::cpu::Kernels &kernels = **render::cpu::select_kernels(render::CpuIsa::Best);
    const auto sample = [&](const std::vector<DVec> &directions, float level)
    {
        std::vector<float> x;
        std::vector<float> y;
        std::vector<float> z;
        for (const DVec &d : directions)
        {
            x.push_back(static_cast<float>(d[0]));
            y.push_back(static_cast<float>(d[1]));
            z.push_back(static_cast<float>(d[2]));
        }
        std::vector<float> levels(directions.size(), level);
        std::array<std::vector<float>, 3> out;
        for (std::vector<float> &o : out)
        {
            o.resize(directions.size());
        }
        render::cpu::checks::SharedArrays arrays;
        arrays.in = { x.data(), y.data(), z.data(), levels.data() };
        arrays.out = { out[0].data(), out[1].data(), out[2].data() };
        arrays.count = directions.size();
        render::cpu::checks::probes_at(kernels).environment(
            env.view, render::cpu::checks::EnvironmentProbe::Cube, arrays
        );
        std::vector<DVec> colors;
        colors.reserve(directions.size());
        for (size_t i = 0; i < directions.size(); ++i)
        {
            colors.push_back({ dbl(out[0][i]), dbl(out[1][i]), dbl(out[2][i]) });
        }
        return colors;
    };
    constexpr double eps = 1e-6;
    for (const float level : { 0.0f, 5.0f })
    {
        // Edges: two axes at +-1, the third swept; each point read from both sides.
        for (size_t a = 0; a < 3; ++a)
        {
            const size_t b = (a + 1) % 3;
            const size_t c = (a + 2) % 3;
            for (const double sa : { -1.0, 1.0 })
            {
                for (const double sb : { -1.0, 1.0 })
                {
                    std::vector<DVec> one;
                    std::vector<DVec> other;
                    for (int i = -8; i <= 8; ++i)
                    {
                        DVec d{};
                        d.at(a) = sa;
                        d.at(b) = sb;
                        d.at(c) = i / 9.0;
                        DVec p = d;
                        p.at(b) *= 1.0 - eps;
                        DVec q = d;
                        q.at(a) *= 1.0 - eps;
                        one.push_back(p);
                        other.push_back(q);
                    }
                    const std::vector<DVec> x = sample(one, level);
                    const std::vector<DVec> y = sample(other, level);
                    for (size_t i = 0; i < x.size(); ++i)
                    {
                        for (size_t ch = 0; ch < 3; ++ch)
                        {
                            ASSERT_NEAR(x[i].at(ch), y[i].at(ch), 1e-3);
                        }
                    }
                }
            }
        }
        // Corners: the three faces' reads at the corner direction agree.
        for (const double sx : { -1.0, 1.0 })
        {
            for (const double sy : { -1.0, 1.0 })
            {
                for (const double sz : { -1.0, 1.0 })
                {
                    const std::vector<DVec> reads = sample(
                        { { sx, sy * (1.0 - eps), sz * (1.0 - eps) },
                          { sx * (1.0 - eps), sy, sz * (1.0 - eps) },
                          { sx * (1.0 - eps), sy * (1.0 - eps), sz } },
                        level
                    );
                    for (size_t ch = 0; ch < 3; ++ch)
                    {
                        ASSERT_NEAR(reads[0].at(ch), reads[1].at(ch), 1e-3);
                        ASSERT_NEAR(reads[0].at(ch), reads[2].at(ch), 1e-3);
                    }
                }
            }
        }
    }
}

// Texels that hold their level's number read as the level asked for, within the cube's levels.
TEST(cpu_shading, cube_levels)
{
    prep::Environment source;
    source.specular.format = prep::TexelFormat::RGBA16F;
    source.specular.layers = 6;
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t s = 32U >> k;
        source.specular.levels.push_back({ s, s, source.specular.texels.size() });
        const std::vector<uint16_t> half(size_t{ 4 } * 6 * s * s, prep::float_to_half(static_cast<float>(k)));
        const size_t at = source.specular.texels.size();
        source.specular.texels.resize(at + (half.size() * sizeof(uint16_t)));
        std::memcpy(source.specular.texels.data() + at, half.data(), half.size() * sizeof(uint16_t));
    }
    const render::cpu::ConvertedEnvironment env = render::cpu::convert_environment(source, nullptr);
    std::vector<float> levels;
    for (int i = -8; i <= 48; ++i)
    {
        levels.push_back(static_cast<float>(i) / 8.0f);
    }
    std::vector<float> x(levels.size(), 0.3f);
    std::vector<float> y(levels.size(), -0.5f);
    std::vector<float> z(levels.size(), 0.8f);
    std::array<std::vector<float>, 3> out;
    out.fill(std::vector<float>(levels.size()));
    render::cpu::checks::SharedArrays arrays;
    arrays.in = { x.data(), y.data(), z.data(), levels.data() };
    arrays.out = { out[0].data(), out[1].data(), out[2].data() };
    arrays.count = levels.size();
    render::cpu::checks::probes_at(**render::cpu::select_kernels(render::CpuIsa::Best))
        .environment(env.view, render::cpu::checks::EnvironmentProbe::Cube, arrays);
    for (const std::vector<float> &channel : out)
    {
        for (size_t i = 0; i < levels.size(); ++i)
        {
            ASSERT_NEAR(channel[i], std::clamp(levels[i], 0.0f, 5.0f), 1e-5f);
        }
    }
}

// Each converted level is prep::add_borders of the decoded level with its face corners averaged,
// and the pool changes no bit of it.
TEST(cpu_shading, converted_cube_is_the_bordered_cube_for_any_pool)
{
    prep::Environment source;
    source.specular.format = prep::TexelFormat::RGBA16F;
    source.specular.layers = 6;
    prep::FloatCube cube;
    cube.size = 64;
    uint32_t n = 0;
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t s = cube.size >> k;
        source.specular.levels.push_back({ s, s, source.specular.texels.size() });
        std::vector<vec3> &level = cube.levels.emplace_back();
        for (size_t i = 0; i < size_t{ s } * s * 6; ++i, ++n)
        {
            // Every texel differs and is exact in half float, so a border reading the wrong
            // texel cannot match by value.
            const size_t row = n / 2048;
            const vec3 c = { static_cast<float>(n % 2048), static_cast<float>(row), static_cast<float>(k) };
            level.push_back(c);
            const std::array<uint16_t, 4> half = { prep::float_to_half(c.x), prep::float_to_half(c.y),
                                                   prep::float_to_half(c.z), prep::float_to_half(1.0f) };
            source.specular.texels.resize(source.specular.texels.size() + sizeof(half));
            std::memcpy(
                source.specular.texels.data() + source.specular.texels.size() - sizeof(half), half.data(), sizeof(half)
            );
        }
    }
    const prep::BorderedCube bordered = prep::add_borders(cube, 0, nullptr);
    const render::cpu::ConvertedEnvironment serial = render::cpu::convert_environment(source, nullptr);
    ASSERT_EQ(serial.view.cube_levels, 6);
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t s = cube.size >> k;
        const size_t stride = size_t{ s } + 2;
        ASSERT_EQ(serial.view.cube_size[k], static_cast<int32_t>(s));
        const float *level = serial.cube.get() + (static_cast<size_t>(serial.view.cube_first[k]) * 3);
        const std::vector<vec3> &want = bordered.levels[k];
        for (size_t i = 0; i < stride * stride * 6; ++i)
        {
            const size_t x = i % stride;
            const size_t y = (i / stride) % stride;
            const bool corner = (x == 0 || x == stride - 1) && (y == 0 || y == stride - 1);
            vec3 expected = want[i];
            if (corner)
            {
                const size_t face_first = i - (y * stride) - x;
                const size_t inner_x = x == 0 ? 1 : stride - 2;
                const size_t inner_y = y == 0 ? 1 : stride - 2;
                expected = (want[face_first + (inner_y * stride) + inner_x] +
                            want[face_first + (inner_y * stride) + x] + want[face_first + (y * stride) + inner_x]) /
                           3.0f;
            }
            const std::array<float, 3> e = { expected.x, expected.y, expected.z };
            for (size_t c = 0; c < 3; ++c)
            {
                if (corner)
                {
                    ASSERT_NEAR(level[(i * 3) + c], e.at(c), 1e-3);
                }
                else
                {
                    ASSERT_TRUE(level[(i * 3) + c] == e.at(c));
                }
            }
        }
    }
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const render::cpu::ConvertedEnvironment pooled = render::cpu::convert_environment(source, &pool);
        ASSERT_EQ(pooled.floats, serial.floats);
        ASSERT_TRUE(std::memcmp(pooled.cube.get(), serial.cube.get(), serial.floats * sizeof(float)) == 0);
    }
}

TEST(cpu_shading, upload_checks_textures_and_budget)
{
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const uint64_t before = cpu->limits().target_budget;
    prep::PreparedScene scene = busy_scene();
    upload(*cpu, scene);
    ASSERT_TRUE(cpu->limits().target_budget < before);
    scene.materials[1].emissive_texture.texture = 5;
    platform::Progress progress;
    bool threw = false;
    try
    {
        cpu->upload(scene, progress);
    }
    catch (const std::out_of_range &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);
}

// Preparation gives every scene with environments a BRDF table, so a shaded frame lit by one
// without it is malformed input, which the GPU backend rejects the same way.
TEST(cpu_shading, image_light_needs_brdf_table)
{
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = busy_scene();
    scene.brdf_table = nullptr;
    upload(*cpu, scene);
    frame::FrameDesc f = busy_frame(32, 24);
    bool threw = false;
    try
    {
        static_cast<void>(cpu->render(f));
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);
    f.draws.clear();
    f.instances.clear();
    f.instance_nodes.clear();
    ASSERT_EQ(cpu->render(f).width, uint32_t{ 32 });
}

// Agreement with the GPU backend. Texture units round filter weights their own way: on this scene
// NVIDIA differs from lavapipe by mean 0.20, p99 1.55, more than the CPU differs from either, so
// the limit allows twice that. The parity runner holds real scenes to the parity limits.
TEST(cpu_shading, gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene = busy_scene();
    // Anisotropic filtering is implementation-defined: on the plane's grazing footprint the GPU
    // drivers disagree with each other by more than the limits.
    scene.samplers[0].anisotropy = 1.0f;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    const frame::FrameDesc f = busy_frame(width, height);
    const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
    const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
    const parity::DiffStats stats =
        parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
    constexpr parity::Limits limits{ .mean = 0.4, .p99 = 3.0, .share = parity::PARITY_LIMITS.share };
    if (!parity::within(stats, limits))
    {
        ASSERT_FAIL(
            "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
            std::to_string(stats.share)
        );
    }
}

// Vertex normals too short to normalize give way to the triangle's, at the same length on both
// backends.
TEST(cpu_shading, short_vertex_normals)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-2.0f, 1.0f)));
    scene.materials.emplace_back();
    const vec3 tilted = normalize(vec3{ 0.6f, 0.3f, 1.0f });
    frame::FrameDesc f = frame_of(48, 48);
    add_draw(f, 0, 0, identity());
    f.lights.push_back(directional({ -0.7f, -0.3f, -0.5f }, 2.0f));
    frame::FrameDesc flat = f;
    flat.look.flat_shading = true;
    const auto images = [&](float length)
    {
        scene.meshes[0].primitives[0].normals.assign(4, tilted * length);
        upload(*cpu, scene);
        upload(*gpu, scene);
        return std::array{ bytes_of(cpu->render(f)), bytes_of(gpu->render(f)), bytes_of(cpu->render(flat)),
                           bytes_of(gpu->render(flat)) };
    };
    const auto close = [](const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
    { return std::ranges::equal(a, b, [](uint8_t p, uint8_t q) { return std::abs(int{ p } - int{ q }) <= 1; }); };
    // Squared, 4e-36 and 2.5e-37.
    const auto unit = images(1.0f);
    const auto smooth = images(2e-18f);
    const auto vanished = images(5e-19f);
    ASSERT_FALSE(close(unit[0], unit[2]));
    for (const size_t backend : { size_t{ 0 }, size_t{ 1 } })
    {
        ASSERT_TRUE(close(smooth.at(backend), unit.at(backend)));
        ASSERT_TRUE(close(vanished.at(backend), unit.at(backend + 2)));
    }
}

namespace
{
    // A one-level RGBA8 image of `size` texels square, every one `texel`.
    prep::PreparedImage constant_image(Pixel texel, uint32_t size = 4)
    {
        return rgba8_image(size, 1, [texel](uint32_t, uint32_t, uint32_t) { return texel; });
    }

    // Adds `image` read through `sampler` and returns its texture index.
    uint32_t add_texture(prep::PreparedScene &scene, prep::PreparedImage image, const prep::Sampler &sampler = {})
    {
        scene.images.push_back(std::move(image));
        scene.samplers.push_back(sampler);
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        return static_cast<uint32_t>(scene.textures.size() - 1);
    }

    // A float image whose texel (x, y) holds its center (x + 0.5, y + 0.5) / size in R and G and
    // `blue` in B, so bilinear reads inside the border return the coordinate itself.
    prep::PreparedImage coordinate_image(uint32_t size, float blue)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA32F;
        image.linear = true;
        image.levels.push_back({ size, size, 0 });
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const std::array<float, 4> texel = { (static_cast<float>(x) + 0.5f) / static_cast<float>(size),
                                                     (static_cast<float>(y) + 0.5f) / static_cast<float>(size), blue,
                                                     1.0f };
                image.texels.resize(image.texels.size() + sizeof(texel));
                std::memcpy(image.texels.data() + image.texels.size() - sizeof(texel), texel.data(), sizeof(texel));
            }
        }
        return image;
    }

    prep::Sampler clamped()
    {
        prep::Sampler s;
        s.wrap_u = prep::Wrap::ClampToEdge;
        s.wrap_v = prep::Wrap::ClampToEdge;
        return s;
    }

    // quad() with the tangent +X and handedness `w` at every vertex.
    prep::PreparedPrimitive tangent_quad(float z, float half, float w, vec2 uv0 = {}, float uv_scale = 0.0f)
    {
        prep::PreparedPrimitive p = quad(z, half, uv0, uv_scale);
        p.tangents.assign(p.positions.size(), vec4{ 1.0f, 0.0f, 0.0f, w });
        return p;
    }

    double unorm(uint8_t code)
    {
        return code / 255.0;
    }

    DVec srgb_texel(const Pixel &texel)
    {
        return { ref::srgb_decode(unorm(texel[0])), ref::srgb_decode(unorm(texel[1])),
                 ref::srgb_decode(unorm(texel[2])) };
    }

    DVec times(const DVec &a, const DVec &b)
    {
        return { a[0] * b[0], a[1] * b[1], a[2] * b[2] };
    }

    // ref::normal_mapped on the frame (n, t, w) and an 8-bit texel.
    DVec mapped(const DVec &n, const DVec &t, double w, const Pixel &texel, double scale)
    {
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        x = { n[0], n[1], n[2], t[0], t[1], t[2], w, unorm(texel[0]), unorm(texel[1]), unorm(texel[2]), scale };
        return ref::normal_mapped(x);
    }

    // brdf_direct_specular at a point with the kernel's clamps, times the light's radiance.
    DVec direct_specular(
        const DVec &diffuse,
        const DVec &f0,
        double roughness,
        const DVec &n,
        const DVec &v,
        const DVec &l,
        double radiance
    )
    {
        const DVec h = unit3(l + v);
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        x = { diffuse[0],
              diffuse[1],
              diffuse[2],
              f0[0],
              f0[1],
              f0[2],
              roughness,
              clamp01(dot3(n, l)),
              std::clamp(dot3(n, v), 1e-4, 1.0),
              clamp01(dot3(n, h)),
              clamp01(dot3(v, h)) };
        return ref::brdf_direct_specular(x) * radiance;
    }

    // The lightmap block of `slot` as the material's only layer, appended to the scene's table.
    void add_lightmap(prep::PreparedScene &scene, prep::Material &m, const prep::TextureSlot &slot)
    {
        const prep::LightmapParams params{ slot };
        const auto words = std::bit_cast<std::array<uint32_t, prep::block_words<prep::LightmapParams>()>>(params);
        m.layer_mask = 1u << static_cast<uint32_t>(prep::Layer::Lightmap);
        m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        scene.layer_table.insert(scene.layer_table.end(), words.begin(), words.end());
    }

    // The pixels of columns [0, columns) of both images are identical.
    bool same_left(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, uint32_t width, uint32_t columns)
    {
        const size_t rows = a.size() / (size_t{ width } * 4);
        for (size_t y = 0; y < rows; ++y)
        {
            const auto at = static_cast<ptrdiff_t>(y * width * 4);
            if (!std::equal(a.begin() + at, a.begin() + at + (static_cast<ptrdiff_t>(columns) * 4), b.begin() + at))
            {
                return false;
            }
        }
        return true;
    }
} // namespace

// A plane whose normal map holds one tilted normal, under a directional light, against the
// shading of that normal in the frame of the tangent +X: at scales 1 and 0.5, and with the
// handedness -1, which turns the bitangent.
TEST(cpu_shading, normal_map)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    constexpr Pixel tilt = { 200, 90, 230, 255 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(tangent_quad(-static_cast<float>(depth), 10.0f, 1.0f)));
    scene.meshes.push_back(mesh_of(tangent_quad(-static_cast<float>(depth), 10.0f, -1.0f)));
    const uint32_t map = add_texture(scene, constant_image(tilt));
    for (const float scale : { 1.0f, 0.5f })
    {
        prep::Material m = material({ 0.8f, 0.6f, 0.4f }, 0.0f, 0.5f);
        m.normal_texture.texture = map;
        m.normal_texture.scale = scale;
        scene.materials.push_back(m);
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const vec3 travel = { 0.3f, -0.4f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    struct Case
    {
        uint32_t mesh;
        uint32_t material;
        double w;
    };
    for (const Case c : { Case{ 0, 0, 1.0 }, Case{ 0, 1, 1.0 }, Case{ 1, 0, -1.0 } })
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.exposure = -1.0f;
        add_draw(f, c.mesh, c.material, identity());
        f.lights.push_back(directional(travel, 1.5f));
        const render::Image &image = cpu->render(f);
        const prep::Material &m = scene.materials[c.material];
        const DVec n = mapped({ 0.0, 0.0, 1.0 }, { 1.0, 0.0, 0.0 }, c.w, tilt, dbl(m.normal_texture.scale));
        for (uint32_t y = 0; y < height; y += 3)
        {
            for (uint32_t x = 0; x < width; x += 3)
            {
                const DVec p = ray_of(width, height, x, y) * depth;
                const DVec want = direct(m, n, unit3(p * -1.0), to_light, 1.5) * 0.5;
                expect_display(
                    pixel(image, x, y), want, 1,
                    "mesh " + std::to_string(c.mesh) + " material " + std::to_string(c.material) + " at " +
                        std::to_string(x) + "," + std::to_string(y)
                );
            }
        }
    }
}

// The plane turned away from the eye and drawn double-sided shows its back: the normal mapped in
// its front face's frame, flipped toward the eye.
TEST(cpu_shading, normal_map_back_face)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    constexpr Pixel tilt = { 200, 90, 230, 255 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(tangent_quad(0.0f, 10.0f, 1.0f)));
    prep::Material m = material({ 0.8f, 0.6f, 0.4f }, 0.0f, 0.5f);
    m.normal_texture.texture = add_texture(scene, constant_image(tilt));
    scene.materials.push_back(m);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const vec3 travel = { 0.3f, -0.4f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    frame::FrameDesc f = frame_of(width, height);
    f.look.exposure = -1.0f;
    // A half turn about +Y: the front faces -Z, its tangent -X.
    add_draw(
        f, 0, 0,
        rows_of({ { { -1.0f, 0.0f, 0.0f, 0.0f },
                    { 0.0f, 1.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, -1.0f, -static_cast<float>(depth) } } })
    );
    f.lights.push_back(directional(travel, 1.5f));
    const render::Image &image = cpu->render(f);
    const DVec n = mapped({ 0.0, 0.0, -1.0 }, { -1.0, 0.0, 0.0 }, 1.0, tilt, 1.0) * -1.0;
    for (uint32_t y = 0; y < height; y += 3)
    {
        for (uint32_t x = 0; x < width; x += 3)
        {
            const DVec p = ray_of(width, height, x, y) * depth;
            const DVec want = direct(m, n, unit3(p * -1.0), to_light, 1.5) * 0.5;
            expect_display(pixel(image, x, y), want, 1, "at " + std::to_string(x) + "," + std::to_string(y));
        }
    }
}

// A normal-mapped quad through a mirrored, non-uniformly scaled instance draws what the same quad
// transformed beforehand draws: positions, unit normals and tangents transformed, the winding
// reversed and the handedness multiplied by the determinant's sign, as a mesh exported that way
// stores them. Baking without that sign changes the image, so the comparison sees it.
TEST(cpu_shading, normal_map_mirrored_instance)
{
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 72;
    const std::array<std::array<float, 4>, 3> mirrored = {
        { { -1.4f, 0.3f, 0.0f, 0.2f }, { 0.0f, 0.7f, 0.2f, -0.1f }, { 0.2f, 0.0f, 1.1f, -4.0f } }
    };
    const prep::PreparedPrimitive base = tangent_quad(0.0f, 1.0f, 1.0f, { 0.0f, 0.0f }, 0.5f);
    const auto baked = [&](float handedness)
    {
        const std::array<std::array<float, 4>, 3> &m = mirrored;
        prep::PreparedPrimitive p = base;
        const auto apply = [&](const vec3 &v, float w)
        {
            return vec3{ (m[0][0] * v.x) + (m[0][1] * v.y) + (m[0][2] * v.z) + (m[0][3] * w),
                         (m[1][0] * v.x) + (m[1][1] * v.y) + (m[1][2] * v.z) + (m[1][3] * w),
                         (m[2][0] * v.x) + (m[2][1] * v.y) + (m[2][2] * v.z) + (m[2][3] * w) };
        };
        const vec3 a = { m[0][0], m[1][0], m[2][0] };
        const vec3 b = { m[0][1], m[1][1], m[2][1] };
        const vec3 c = { m[0][2], m[1][2], m[2][2] };
        const vec3 ca = cross(b, c);
        const vec3 cb = cross(c, a);
        const vec3 cc = cross(a, b);
        const float det = dot(a, ca);
        const auto unit = [](const vec3 &v) { return v * (1.0f / std::sqrt(dot(v, v))); };
        for (size_t i = 0; i < p.positions.size(); ++i)
        {
            p.positions[i] = apply(p.positions[i], 1.0f);
            const vec3 n = base.normals[i];
            p.normals[i] = unit(((ca * n.x) + (cb * n.y) + (cc * n.z)) * (det < 0.0f ? -1.0f : 1.0f));
            const vec4 &t = base.tangents[i];
            p.tangents[i] = vec4(unit(apply({ t.x, t.y, t.z }, 0.0f)), t.w * handedness);
        }
        for (size_t i = 0; i < p.indices.size(); i += 3)
        {
            std::swap(p.indices[i + 1], p.indices[i + 2]);
        }
        return p;
    };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(base));
    scene.meshes.push_back(mesh_of(baked(-1.0f)));
    scene.meshes.push_back(mesh_of(baked(1.0f)));
    // Tilts that differ along both axes, so a turned tangent or bitangent shows.
    prep::Material m = material({ 0.8f, 0.5f, 0.3f }, 0.0f, 0.4f);
    m.normal_texture.texture = add_texture(
        scene,
        rgba8_image(
            16, 1, [](uint32_t, uint32_t x, uint32_t y)
            { return Pixel{ static_cast<uint8_t>(40 + (12 * x)), static_cast<uint8_t>(220 - (12 * y)), 200, 255 }; }
        ),
        clamped()
    );
    scene.materials.push_back(m);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto lit = [](frame::FrameDesc &f)
    {
        f.lights.push_back(directional({ 0.4f, -0.6f, -0.7f }, 2.0f));
        frame::Light point;
        point.position = { -2.0f, 1.0f, -1.0f };
        point.radiance = { 8.0f, 8.0f, 8.0f };
        point.range = std::numeric_limits<float>::infinity();
        f.lights.push_back(point);
    };
    const auto image_of = [&](uint32_t mesh)
    {
        frame::FrameDesc f = frame_of(width, height);
        if (mesh == 0)
        {
            add_draw(f, 0, 0, rows_of(mirrored), true);
        }
        else
        {
            add_draw(f, mesh, 0, identity());
        }
        lit(f);
        return bytes_of(cpu->render(f));
    };
    const std::vector<uint8_t> instanced = image_of(0);
    const auto compare = [&](uint32_t mesh)
    {
        const std::vector<uint8_t> other = image_of(mesh);
        return parity::compare({ width, height, instanced.data() }, { width, height, other.data() }, nullptr);
    };
    const parity::DiffStats same = compare(1);
    if (!parity::within(same, parity::PARITY_LIMITS) || same.p99 >= 1.0)
    {
        ASSERT_FAIL(
            "mean " + std::to_string(same.mean) + ", p99 " + std::to_string(same.p99) + ", share " +
            std::to_string(same.share)
        );
    }
    ASSERT_TRUE(!parity::within(compare(2), parity::PARITY_LIMITS));
}

// The same quad through instances of extreme scales, with its mesh scaled the other way, draws the
// same image on both backends: plain and normal-mapped, mirrored and with axes that differ, and its
// AO reads the same normals.
TEST(cpu_shading, normals_at_any_scale)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const vec3 tilted = normalize(vec3{ 0.6f, 0.3f, 1.0f });
    const vec3 across = normalize(vec3{ 1.0f, 0.0f, -0.6f });
    const auto times_each = [](const vec3 &a, const vec3 &b) { return vec3{ a.x * b.x, a.y * b.y, a.z * b.z }; };
    // Its largest component to 1 first, so that no length on the way leaves a float's range.
    const auto unit = [](const vec3 &v)
    { return normalize(v * (1.0f / std::max({ std::abs(v.x), std::abs(v.y), std::abs(v.z) }))); };
    const auto images = [&](const vec3 &scale)
    {
        const bool mirrored = (scale.x < 0.0f) != ((scale.y < 0.0f) != (scale.z < 0.0f));
        prep::PreparedPrimitive quad = tangent_quad(-2.0f, 1.0f, mirrored ? -1.0f : 1.0f);
        const vec3 inverse = { 1.0f / scale.x, 1.0f / scale.y, 1.0f / scale.z };
        for (vec3 &p : quad.positions)
        {
            p = times_each(p, inverse);
        }
        std::ranges::fill(quad.normals, unit(times_each(tilted, scale)));
        for (vec4 &t : quad.tangents)
        {
            t = vec4(unit(times_each(across, inverse)), t.w);
        }
        if (mirrored)
        {
            for (size_t i = 0; i < quad.indices.size(); i += 3)
            {
                std::swap(quad.indices[i + 1], quad.indices[i + 2]);
            }
        }
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(std::move(quad)));
        scene.materials.push_back(material({ 0.8f, 0.5f, 0.3f }, 0.0f, 0.4f));
        scene.materials.push_back(scene.materials[0]);
        scene.materials[1].normal_texture.texture = add_texture(scene, constant_image({ 200, 90, 230, 255 }));
        upload(*cpu, scene);
        upload(*gpu, scene);
        std::vector<std::vector<uint8_t>> out;
        for (const uint32_t m : { 0U, 1U })
        {
            frame::FrameDesc f = frame_of(48, 48);
            add_draw(
                f, 0, m,
                rows_of(
                    { { { scale.x, 0.0f, 0.0f, 0.0f }, { 0.0f, scale.y, 0.0f, 0.0f }, { 0.0f, 0.0f, scale.z, 0.0f } } }
                ),
                mirrored
            );
            f.lights.push_back(directional({ -0.7f, -0.3f, -0.5f }, 2.0f));
            f.lights.push_back(ambient(0.3f));
            f.look.ao = true;
            f.ao_radius = 0.5f;
            out.push_back(bytes_of(cpu->render(f)));
            out.push_back(bytes_of(gpu->render(f)));
        }
        return out;
    };
    const auto exponent = [](float v) { return "1e" + std::to_string(std::lround(std::log10(std::abs(v)))); };
    const auto unscaled = images({ 1.0f, 1.0f, 1.0f });
    ASSERT_FALSE(unscaled[0] == unscaled[2]);
    for (const vec3 &scale : { vec3{ 1e-17f, 1e-17f, 1e-17f }, vec3{ 1e-8f, 1e-8f, 1e-8f }, vec3{ 1e10f, 1e10f, 1e10f },
                               vec3{ 1e17f, 1e17f, 1e17f }, vec3{ -1e-17f, 1e-17f, 1e-17f },
                               vec3{ -1e17f, 1e17f, 1e17f }, vec3{ 1.0f, 1.0f, 1e8f }, vec3{ 1e-3f, 1e-3f, 1e5f } })
    {
        const auto scaled = images(scale);
        for (size_t i = 0; i < scaled.size(); ++i)
        {
            if (!std::ranges::equal(
                    scaled[i], unscaled[i], [](uint8_t p, uint8_t q) { return std::abs(int{ p } - int{ q }) <= 1; }
                ))
            {
                ASSERT_FAIL(
                    "image " + std::to_string(i) + " at scales of x " + exponent(scale.x) + " and z " +
                    exponent(scale.z)
                );
            }
        }
    }
}

// An occlusion texel of 64 / 255 at strengths 1 and 0.5 weights the ambient light and the image
// light by 1 + strength (occlusion - 1), as an exposure of that weight on the material without
// the map does, and leaves a directional light alone. The last material reads it from an
// occlusion-roughness-metallic map, whose one sample serves all three slots.
TEST(cpu_shading, occlusion)
{
    constexpr uint32_t width = 48;
    constexpr uint32_t height = 32;
    constexpr uint8_t occluded = 64;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-3.0f, 10.0f)));
    const uint32_t map = add_texture(scene, constant_image({ occluded, 0, 0, 255 }));
    const prep::Material plain = material({ 0.6f, 0.6f, 0.6f }, 0.0f, 0.6f);
    scene.materials.push_back(plain);
    for (const float strength : { 1.0f, 0.5f })
    {
        prep::Material m = plain;
        m.occlusion_texture.texture = map;
        m.occlusion_texture.scale = strength;
        scene.materials.push_back(m);
    }
    prep::Material orm = plain;
    orm.occlusion_texture.texture = add_texture(scene, constant_image({ occluded, 255, 0, 255 }));
    orm.roughness_texture = orm.occlusion_texture;
    orm.roughness_texture.channel = static_cast<uint32_t>(prep::Channel::G);
    orm.metallic_texture = orm.occlusion_texture;
    orm.metallic_texture.channel = static_cast<uint32_t>(prep::Channel::B);
    scene.materials.push_back(orm);
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    enum class Light : uint8_t
    {
        Directional,
        Ambient,
        Environment,
    };
    const auto image_of = [&](uint32_t m, Light light, float exposure)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.exposure = exposure;
        add_draw(f, 0, m, identity());
        if (light == Light::Directional)
        {
            f.lights.push_back(directional({ 0.3f, -0.4f, -1.0f }, 1.5f));
        }
        else if (light == Light::Ambient)
        {
            f.lights.push_back(ambient(0.8f));
        }
        else
        {
            f.look.environment = 0;
        }
        return bytes_of(cpu->render(f));
    };
    for (uint32_t m = 1; m < scene.materials.size(); ++m)
    {
        ASSERT_TRUE(image_of(m, Light::Directional, 0.0f) == image_of(0, Light::Directional, 0.0f));
        const double weight = 1.0 + (dbl(scene.materials[m].occlusion_texture.scale) * (unorm(occluded) - 1.0));
        for (const Light light : { Light::Ambient, Light::Environment })
        {
            const std::vector<uint8_t> got = image_of(m, light, 0.0f);
            const std::vector<uint8_t> want = image_of(0, light, static_cast<float>(std::log2(weight)));
            int worst = 0;
            for (size_t i = 0; i < got.size(); ++i)
            {
                worst = std::max(worst, std::abs(static_cast<int>(got[i]) - static_cast<int>(want[i])));
            }
            if (worst > 1)
            {
                ASSERT_FAIL(
                    "material " + std::to_string(m) + " light " + std::to_string(static_cast<int>(light)) +
                    ": off by " + std::to_string(worst) + " codes"
                );
            }
        }
    }
}

// Textures that share a footprint are read together, and each group decodes the texels of its own
// slots. Constant images look the same through any transform, which splits them into groups.
TEST(cpu_shading, texture_groups_decode_their_own_texels)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-3.0f, 10.0f)));
    prep::Material together = material({ 1.0f, 1.0f, 1.0f }, 1.0f, 1.0f);
    together.emissive = { 1.0f, 1.0f, 1.0f };
    together.base_color_texture.texture = add_texture(scene, constant_image({ 140, 90, 60, 255 }));
    together.roughness_texture.texture = add_texture(scene, constant_image({ 0, 100, 150, 255 }));
    together.roughness_texture.channel = static_cast<uint32_t>(prep::Channel::G);
    // A second channel, since a group of one is read without decoding.
    together.metallic_texture = together.roughness_texture;
    together.metallic_texture.channel = static_cast<uint32_t>(prep::Channel::B);
    together.emissive_texture.texture = add_texture(scene, constant_image({ 30, 60, 90, 255 }));
    prep::Material apart = together;
    apart.roughness_texture.transform[2] = 0.25f;
    apart.metallic_texture.transform[2] = 0.25f;
    apart.emissive_texture.transform[2] = 0.5f;
    scene.materials = { together, apart };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto image_of = [&](uint32_t m)
    {
        frame::FrameDesc f = frame_of(48, 32);
        add_draw(f, 0, m, identity());
        f.lights.push_back(directional({ 0.3f, -0.4f, -1.0f }, 1.5f));
        return bytes_of(cpu->render(f));
    };
    ASSERT_TRUE(image_of(0) == image_of(1));
}

// Specular-glossiness under a directional light against brdf_direct_specular: from the factors,
// from one texture's sRGB RGB as F0 and linear alpha as glossiness, and with the glossiness in
// another texture's channel.
TEST(cpu_shading, specular_glossiness)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    constexpr Pixel packed = { 180, 140, 100, 200 };
    constexpr Pixel gloss = { 0, 150, 0, 255 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-static_cast<float>(depth), 10.0f)));
    const uint32_t packed_texture = add_texture(scene, constant_image(packed));
    const uint32_t gloss_texture = add_texture(scene, constant_image(gloss));
    prep::Material sg = material({ 0.8f, 0.5f, 0.3f }, 0.0f, 0.4f);
    sg.specular_glossiness = true;
    sg.specular = { 0.9f, 0.7f, 0.5f };
    scene.materials.push_back(sg);
    sg.specular_texture.texture = packed_texture;
    sg.glossiness_texture.texture = packed_texture;
    sg.glossiness_texture.channel = static_cast<uint32_t>(prep::Channel::A);
    scene.materials.push_back(sg);
    sg.glossiness_texture.texture = gloss_texture;
    sg.glossiness_texture.channel = static_cast<uint32_t>(prep::Channel::G);
    scene.materials.push_back(sg);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const vec3 travel = { 0.3f, -0.4f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    const std::array<double, 3> glossiness = { 1.0, unorm(packed[3]), unorm(gloss[1]) };
    for (uint32_t m = 0; m < scene.materials.size(); ++m)
    {
        const prep::Material &mat = scene.materials[m];
        frame::FrameDesc f = frame_of(width, height);
        f.look.exposure = -1.0f;
        add_draw(f, 0, m, identity());
        f.lights.push_back(directional(travel, 1.5f));
        const render::Image &image = cpu->render(f);
        DVec f0 = wide(mat.specular);
        if (m > 0)
        {
            f0 = times(f0, srgb_texel(packed));
        }
        const double roughness = 1.0 - ((1.0 - dbl(mat.roughness)) * glossiness.at(m));
        const DVec diffuse = { dbl(mat.base_color.x), dbl(mat.base_color.y), dbl(mat.base_color.z) };
        for (uint32_t y = 0; y < height; y += 3)
        {
            for (uint32_t x = 0; x < width; x += 3)
            {
                const DVec p = ray_of(width, height, x, y) * depth;
                const DVec want =
                    direct_specular(diffuse, f0, roughness, { 0.0, 0.0, 1.0 }, unit3(p * -1.0), to_light, 1.5) * 0.5;
                expect_display(
                    pixel(image, x, y), want, 1,
                    "material " + std::to_string(m) + " at " + std::to_string(x) + "," + std::to_string(y)
                );
            }
        }
    }
}

// A specular-glossiness sphere under a uniform environment of radiance 1 against
// ibl_radiance_specular on the BRDF table's values.
TEST(cpu_shading, specular_glossiness_environment)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 64;
    constexpr double depth = 3.0;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    prep::Material sg = material({ 0.5f, 0.6f, 0.4f }, 0.0f, 0.5f);
    sg.specular_glossiness = true;
    sg.specular = { 0.25f, 0.15f, 0.05f };
    scene.materials.push_back(sg);
    scene.environments.push_back(prepared_environment(32, [](const DVec &) { return DVec{ 1.0, 1.0, 1.0 }; }));
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(width, height);
    f.look.environment = 0;
    f.look.exposure = -1.0f;
    add_draw(
        f, 0, 0,
        rows_of({ { { 1.0f, 0.0f, 0.0f, 0.0f },
                    { 0.0f, 1.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, 1.0f, -static_cast<float>(depth) } } })
    );
    const render::Image &image = cpu->render(f);
    size_t checked = 0;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            // The ray's hit on the analytic sphere, kept away from the silhouette.
            const DVec dir = unit3(ray_of(width, height, x, y));
            const DVec center = { 0.0, 0.0, -depth };
            const double along = dot3(dir, center);
            const double miss = dot3(center, center) - (along * along);
            if (miss > 0.8)
            {
                continue;
            }
            const DVec p = dir * (along - std::sqrt(1.0 - miss));
            const double n_dot_v = std::clamp(dot3(unit3(p - center), dir * -1.0), 1e-4, 1.0);
            const double rough = dbl(sg.roughness);
            std::array<double, render::cpu::checks::SHARED_INPUTS> in{};
            in = { dbl(sg.base_color.x),
                   dbl(sg.base_color.y),
                   dbl(sg.base_color.z),
                   dbl(sg.specular.x),
                   dbl(sg.specular.y),
                   dbl(sg.specular.z),
                   rough,
                   n_dot_v,
                   brdf_lut(*scene.brdf_table, n_dot_v, rough, 0),
                   brdf_lut(*scene.brdf_table, n_dot_v, rough, 1),
                   1.0,
                   1.0,
                   1.0,
                   PI,
                   PI,
                   PI };
            const DVec want = ref::ibl_radiance_specular(in);
            const Pixel got = pixel(image, x, y);
            for (size_t c = 0; c < 3; ++c)
            {
                const double value = ref::srgb_decode(got.at(c) / 255.0) * 2.0;
                if (std::abs(value - want.at(c)) > (0.02 * want.at(c)) + 0.006)
                {
                    ASSERT_FAIL(
                        "at " + std::to_string(x) + "," + std::to_string(y) + " channel " + std::to_string(c) + ": " +
                        std::to_string(value) + " != " + std::to_string(want.at(c))
                    );
                }
            }
            ++checked;
        }
    }
    ASSERT_TRUE(checked > 400);
}

// An unlit material shows its base color factor times its texture times the vertex color, under
// lights, an environment and an emissive factor that a lit material would add.
TEST(cpu_shading, unlit)
{
    constexpr uint32_t width = 48;
    constexpr uint32_t height = 32;
    constexpr Pixel texel = { 200, 160, 120, 255 };
    prep::PreparedScene scene;
    prep::PreparedPrimitive p = quad(-3.0f, 10.0f);
    p.colors.assign(p.positions.size(), prep::Color16{ 52428, 58982, 45875, 65535 });
    scene.meshes.push_back(mesh_of(p));
    prep::Material m = material({ 0.9f, 0.8f, 1.0f }, 0.0f, 1.0f);
    m.unlit = true;
    m.emissive = { 0.5f, 0.5f, 0.5f };
    m.base_color_texture.texture = add_texture(scene, constant_image(texel));
    scene.materials.push_back(m);
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(width, height);
    f.look.environment = 0;
    add_draw(f, 0, 0, identity());
    f.lights.push_back(directional({ 0.3f, -0.4f, -1.0f }, 3.0f));
    f.lights.push_back(ambient(1.0f));
    const render::Image &image = cpu->render(f);
    const DVec color = { 52428.0 / 65535.0, 58982.0 / 65535.0, 45875.0 / 65535.0 };
    const DVec want = times(times(DVec{ 0.9, 0.8, 1.0 }, srgb_texel(texel)), color);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            expect_display(pixel(image, x, y), want, 1, "at " + std::to_string(x) + "," + std::to_string(y));
        }
    }
}

namespace
{
    // Two quads at depth 3 meeting at x = 0 inside the same runs of eight pixels, with tangents and
    // a second UV set, which spans [0, 1] over each quad.
    std::array<prep::PreparedPrimitive, 2> halves()
    {
        std::array<prep::PreparedPrimitive, 2> out;
        for (size_t side = 0; side < 2; ++side)
        {
            const float x0 = side == 0 ? -3.0f : 0.0f;
            prep::PreparedPrimitive &p = out.at(side);
            p.positions = {
                { x0, -3.0f, -3.0f }, { x0 + 3.0f, -3.0f, -3.0f }, { x0 + 3.0f, 3.0f, -3.0f }, { x0, 3.0f, -3.0f }
            };
            p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
            p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
            p.uvs.resize(2);
            for (const vec3 &q : p.positions)
            {
                p.uvs[0].emplace_back(q.x * 0.7f, q.y * 0.7f);
                p.uvs[1].emplace_back((q.x - x0) / 3.0f, (q.y + 3.0f) / 6.0f);
            }
            p.indices = { 0, 1, 2, 0, 2, 3 };
        }
        return out;
    }
} // namespace

// The lightmap layer multiplies the lit result by its texel, read on UV set 1 through the slot's
// transform. A material without the layer shades as it does alone, in a frame and in runs it
// shares with one that has it.
TEST(cpu_shading, lightmap)
{
    constexpr uint32_t width = 70; // the quads meet at pixel 35, inside a run
    constexpr uint32_t height = 48;
    constexpr double depth = 3.0;
    constexpr float blue = 0.75f;
    prep::PreparedScene scene;
    for (prep::PreparedPrimitive &p : halves())
    {
        scene.meshes.push_back(mesh_of(std::move(p)));
    }
    const prep::Material plain = material({ 0.7f, 0.7f, 0.6f }, 0.0f, 0.6f);
    prep::TextureSlot slot;
    slot.texture = add_texture(scene, coordinate_image(64, blue), clamped());
    slot.uv_set = 1;
    slot.transform = { 0.5f, 0.1f, 0.2f, -0.1f, 0.6f, 0.15f };
    prep::Material layered = plain;
    add_lightmap(scene, layered, slot);
    scene.materials = { layered, plain };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    const vec3 travel = { 0.3f, -0.4f, -1.0f };
    const DVec to_light = unit3(wide(travel) * -1.0);
    const auto frame_with = [&](std::initializer_list<std::pair<uint32_t, uint32_t>> draws)
    {
        frame::FrameDesc f = frame_of(width, height);
        for (const auto &[mesh, m] : draws)
        {
            add_draw(f, mesh, m, identity());
        }
        f.lights.push_back(directional(travel, 1.5f));
        return f;
    };
    const auto mirror = [](const std::vector<uint8_t> &image)
    {
        std::vector<uint8_t> out(image.size());
        for (size_t y = 0; y < height; ++y)
        {
            for (size_t x = 0; x < width; ++x)
            {
                std::memcpy(&out[((y * width) + x) * 4], &image[((y * width) + (width - 1 - x)) * 4], 4);
            }
        }
        return out;
    };
    // The plain material's pixels on the right, alone and beside the layered one.
    const std::vector<uint8_t> alone = mirror(bytes_of(cpu->render(frame_with({ { 1, 1 } }))));
    const std::vector<uint8_t> mixed = bytes_of(cpu->render(frame_with({ { 0, 0 }, { 1, 1 } })));
    ASSERT_TRUE(same_left(alone, mirror(mixed), width, (width / 2) - 1));

    // Without the layer the left quad is the lit result; with it, that times the texel.
    const std::vector<uint8_t> unlayered = bytes_of(cpu->render(frame_with({ { 0, 1 } })));
    const auto at = [&](const std::vector<uint8_t> &image, uint32_t x, uint32_t y)
    {
        const size_t i = ((size_t{ y } * width) + x) * 4;
        return Pixel{ image[i], image[i + 1], image[i + 2], image[i + 3] };
    };
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x + 1 < width / 2; ++x)
        {
            const DVec p = ray_of(width, height, x, y) * depth;
            const DVec lit = direct(plain, { 0.0, 0.0, 1.0 }, unit3(p * -1.0), to_light, 1.5);
            const double u = (p[0] + 3.0) / 3.0;
            const double v = (p[1] + 3.0) / 6.0;
            const double s = (0.5 * u) + (0.1 * v) + 0.2;
            const double t = 1.0 - ((-0.1 * u) + (0.6 * v) + 0.15);
            const std::string where = "at " + std::to_string(x) + "," + std::to_string(y);
            expect_display(at(unlayered, x, y), lit, 1, where);
            expect_display(at(mixed, x, y), times(lit, { s, t, static_cast<double>(blue) }), 1, where);
        }
    }
}

// Malformed layer data and slots fail the upload rather than reading past the tables they index.
TEST(cpu_shading, upload_checks_materials)
{
    prep::PreparedScene scene = busy_scene();
    prep::TextureSlot slot;
    slot.texture = 0;
    add_lightmap(scene, scene.materials[1], slot);
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto rejects = [&](const prep::PreparedScene &bad)
    {
        platform::Progress progress;
        try
        {
            cpu->upload(bad, progress);
        }
        catch (const std::out_of_range &)
        {
            return true;
        }
        return false;
    };
    prep::PreparedScene past = scene;
    past.materials[1].layer_offset = 1;
    ASSERT_TRUE(rejects(past));
    prep::PreparedScene blockless = scene;
    blockless.materials[1].layer_mask |= 1u << static_cast<uint32_t>(prep::Layer::Specular);
    ASSERT_TRUE(rejects(blockless));
    prep::PreparedScene empty = scene;
    empty.layer_table.assign(empty.layer_table.size(), 0xFFFFFFFFU);
    ASSERT_TRUE(rejects(empty));
    prep::PreparedScene set = scene;
    set.materials[1].base_color_texture = slot;
    set.materials[1].base_color_texture.uv_set = scene::NONE;
    ASSERT_TRUE(rejects(set));
}

namespace
{
    // A smooth normal map, a packed specular-glossiness map, a lightmap and a checker, in that
    // texture order.
    void add_material_textures(prep::PreparedScene &scene)
    {
        const auto ramp = [](uint32_t a, uint32_t b) { return static_cast<uint8_t>(std::min<uint32_t>(255, a + b)); };
        add_texture(
            scene, rgba8_image(
                       32, 6, [&](uint32_t k, uint32_t x, uint32_t y)
                       { return Pixel{ ramp(70, (x << k) * 4), ramp(90, (y << k) * 3), 220, 255 }; }
                   )
        );
        add_texture(
            scene, rgba8_image(
                       32, 6, [&](uint32_t k, uint32_t x, uint32_t y)
                       { return Pixel{ ramp(120, (x << k) * 3), 140, ramp(60, (y << k) * 2), ramp(90, (x << k) * 4) }; }
                   )
        );
        add_texture(
            scene, rgba8_image(
                       32, 6, [&](uint32_t k, uint32_t x, uint32_t y)
                       { return Pixel{ ramp(60, (x << k) * 6), ramp(80, (y << k) * 5), 200, 255 }; }
                   )
        );
        add_texture(
            scene, rgba8_image(
                       64, 7,
                       [](uint32_t k, uint32_t x, uint32_t y)
                       {
                           const uint32_t cell = std::max<uint32_t>(1, 8U >> k);
                           const auto c = static_cast<uint8_t>(((((x / cell) + (y / cell)) % 2) * 100) + 80);
                           return Pixel{ c, static_cast<uint8_t>(255 - c), 160, 255 };
                       }
                   )
        );
    }

    // Each material model and map, and the lightmap layer: a normal-mapped and occluded
    // metallic-roughness material, a specular-glossiness one with its packed map, an unlit one, a
    // lightmapped and normal-mapped one, and a plain one.
    void add_feature_materials(prep::PreparedScene &scene)
    {
        prep::Material mapped_material = material({ 0.9f, 0.8f, 0.7f }, 0.2f, 0.5f);
        mapped_material.base_color_texture.texture = 3;
        mapped_material.normal_texture.texture = 0;
        mapped_material.normal_texture.scale = 0.8f;
        mapped_material.occlusion_texture.texture = 2;
        mapped_material.occlusion_texture.scale = 0.7f;
        prep::Material glossy = material({ 0.6f, 0.4f, 0.3f }, 0.0f, 0.3f);
        glossy.specular_glossiness = true;
        glossy.specular = { 0.8f, 0.7f, 0.6f };
        glossy.specular_texture.texture = 1;
        glossy.glossiness_texture.texture = 1;
        glossy.glossiness_texture.channel = static_cast<uint32_t>(prep::Channel::A);
        prep::Material unlit = material({ 0.9f, 0.9f, 0.8f }, 0.0f, 1.0f);
        unlit.unlit = true;
        unlit.base_color_texture.texture = 3;
        prep::Material baked = material({ 0.8f, 0.8f, 0.8f }, 0.0f, 0.6f);
        baked.normal_texture.texture = 0;
        prep::TextureSlot slot;
        slot.texture = 2;
        slot.uv_set = 1;
        slot.transform = { 0.9f, 0.0f, 0.05f, 0.0f, 0.9f, 0.05f };
        add_lightmap(scene, baked, slot);
        scene.materials = { mapped_material, glossy, unlit, baked, material({ 0.95f, 0.6f, 0.3f }, 1.0f, 0.25f) };
    }

    // sphere() with the tangent along its U direction.
    prep::PreparedPrimitive tangent_sphere(uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p = sphere(rings, segments);
        for (const vec3 &n : p.normals)
        {
            const float horizontal = std::sqrt((n.x * n.x) + (n.z * n.z));
            p.tangents.push_back(
                horizontal > 0.0f ? vec4{ -n.z / horizontal, 0.0f, -n.x / horizontal, 1.0f }
                                  : vec4{ 1.0f, 0.0f, 0.0f, 1.0f }
            );
        }
        p.uvs.push_back(p.uvs[0]);
        return p;
    }

    // Spheres and a mirrored plane with every material feature in the sky environment, for the
    // determinism and agreement tests.
    prep::PreparedScene material_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(tangent_sphere(24, 48)));
        prep::PreparedPrimitive plane = tangent_quad(0.0f, 1.0f, 1.0f, { 0.0f, 0.0f }, 0.5f);
        plane.uvs.push_back(plane.uvs[0]);
        scene.meshes.push_back(mesh_of(plane));
        add_material_textures(scene);
        add_feature_materials(scene);
        scene.environments.push_back(sky_environment());
        scene.brdf_table = prepared_brdf();
        return scene;
    }

    frame::FrameDesc material_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = busy_frame(width, height);
        f.draws.clear();
        f.instances.clear();
        f.instance_nodes.clear();
        add_draw(
            f, 0, 0,
            rows_of({ { { 1.0f, 0.0f, 0.0f, -1.2f }, { 0.0f, 1.0f, 0.0f, 0.3f }, { 0.0f, 0.0f, 1.0f, -4.0f } } })
        );
        add_draw(
            f, 0, 1,
            rows_of({ { { 0.8f, 0.0f, 0.0f, 1.1f }, { 0.0f, 0.8f, 0.0f, 0.4f }, { 0.0f, 0.0f, 0.8f, -3.6f } } })
        );
        add_draw(
            f, 0, 2,
            rows_of({ { { 0.3f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.3f, 0.0f, 0.9f }, { 0.0f, 0.0f, 0.3f, -3.0f } } })
        );
        // Mirrored in x and tilted toward the eye.
        add_draw(
            f, 1, 3,
            rows_of({ { { -2.4f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.8f, 1.6f, -1.0f }, { 0.0f, -1.6f, 0.8f, -4.0f } } }),
            true
        );
        add_draw(
            f, 0, 4,
            rows_of({ { { 0.4f, 0.0f, 0.0f, 0.9f }, { 0.0f, 0.4f, 0.0f, -0.8f }, { 0.0f, 0.0f, 0.4f, -3.2f } } })
        );
        f.lights.push_back(ambient(0.3f));
        return f;
    }
} // namespace

// Every new path gives a pixel the values it gets alone: each material beside one of another
// model, the specular-glossiness, unlit and lightmap branches taken for part of a run, and a plain
// material in a tile that compiles the layer hooks.
TEST(cpu_shading, material_runs_do_not_matter)
{
    // The quads meet at pixel 35, inside a run. In the lower tiles the left one covers 3 by 15 pixels,
    // so its last fragments share a run with the right one's.
    constexpr uint32_t width = 70;
    constexpr uint32_t height = 47;
    prep::PreparedScene scene;
    for (prep::PreparedPrimitive &p : halves())
    {
        scene.meshes.push_back(mesh_of(std::move(p)));
    }
    add_material_textures(scene);
    add_feature_materials(scene);
    const auto opaque = static_cast<uint32_t>(scene.materials.size());
    for (const float amount : { 0.4f, 0.9f })
    {
        const prep::Material glass = render_test::transmissive(
            material({ 0.9f, 0.8f, 0.7f }, 0.0f, 0.3f), amount, prep::AlphaClass::Opaque, scene
        );
        scene.materials.push_back(render_test::with_volume(
            glass,
            { .thickness = amount, .attenuation_distance = 1.0f - amount, .attenuation_color = { amount, 0.5f, 0.2f } },
            scene
        ));
    }
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto class_of = [&](uint32_t m) { return m < opaque ? frame::DrawClass::Opaque : frame::DrawClass::Blend; };
    const auto image_of = [&](uint32_t left, std::optional<uint32_t> right)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.environment = 0;
        f.look.background_colors = { vec3{ 0.5f, 0.6f, 0.7f }, vec3{ 0.5f, 0.6f, 0.7f } };
        add_draw(f, 0, left, identity());
        f.draws.back().draw_class = class_of(left);
        if (right)
        {
            add_draw(f, 1, *right, identity());
            f.draws.back().draw_class = class_of(*right);
        }
        f.lights.push_back(directional({ 0.2f, -0.3f, -1.0f }, 2.0f));
        f.lights.push_back(ambient(0.4f));
        return bytes_of(cpu->render(f));
    };
    const auto count = static_cast<uint32_t>(scene.materials.size());
    for (uint32_t left = 0; left < count; ++left)
    {
        for (uint32_t right = 0; right < count; ++right)
        {
            // Glass shows an opaque neighbor through its rough surface.
            if (left != right && (left < opaque || right >= opaque) &&
                !same_left(image_of(left, std::nullopt), image_of(left, right), width, (width / 2) - 1))
            {
                ASSERT_FAIL("material " + std::to_string(left) + " beside " + std::to_string(right));
            }
        }
    }
}

// Columns of one to three pixels, whose runs of eight pixels hold up to eight materials: with values of
// their own under a program they share, with programs of their own, and on primitives with and
// without vertex colors. Every pixel is the one its material gives alone, in every style.
TEST(cpu_shading, mixed_materials)
{
    constexpr uint32_t width = 131;
    constexpr uint32_t height = 40;
    constexpr double depth = 3.0;
    prep::PreparedScene scene;
    add_material_textures(scene);
    add_feature_materials(scene);
    for (uint32_t i = 0; i < 6; ++i)
    {
        const float step = 0.15f * static_cast<float>(i);
        prep::Material m = material({ 0.1f + step, 0.9f - step, 0.5f }, i % 2 == 0 ? step : 0.0f, 1.0f - step);
        m.emissive = { 0.0f, 0.1f * step, 0.2f * step };
        m.ior = 1.2f + step;
        scene.materials.push_back(m);
    }
    // Images of a size each, which share a program, and float ones, whose filter reads one image a vector.
    const std::array<uint32_t, 5> images = {
        add_texture(
            scene,
            rgba8_image(
                8, 4, [](uint32_t k, uint32_t x, uint32_t y)
                { return Pixel{ static_cast<uint8_t>(x << (k + 5)), static_cast<uint8_t>(y << (k + 5)), 90, 255 }; }
            )
        ),
        add_texture(scene, constant_image({ 200, 40, 90, 255 }, 1)),
        3,
        add_texture(scene, coordinate_image(8, 0.25f)),
        add_texture(scene, coordinate_image(32, 0.75f)),
    };
    for (const uint32_t image : images)
    {
        prep::Material m = material({ 0.9f, 0.8f, 1.0f }, 0.5f, 0.9f);
        m.base_color_texture.texture = image;
        m.roughness_texture.texture = image;
        m.roughness_texture.channel = static_cast<uint32_t>(prep::Channel::G);
        scene.materials.push_back(m);
    }
    const auto count = static_cast<uint32_t>(scene.materials.size());
    // The material of each column of pixels.
    std::array<uint32_t, width> owner{};
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same columns every run
    std::mt19937 random(11);
    uint32_t runs = 0;
    for (uint32_t x = 0; x < width; ++runs)
    {
        // Every material has a run of its own first.
        const uint32_t m = runs < count ? runs : random_below(random, count);
        for (const uint32_t end = std::min(width, x + 1 + random_below(random, 3)); x < end; ++x)
        {
            owner.at(x) = m;
        }
    }
    std::vector<prep::PreparedPrimitive> columns(count);
    const auto left_of = [&](uint32_t x) { return static_cast<float>(depth * ray_of(width, height, x - 0.5, 0)[0]); };
    for (uint32_t x = 0; x < width; ++x)
    {
        prep::PreparedPrimitive &p = columns[owner.at(x)];
        const auto first = static_cast<uint32_t>(p.positions.size());
        const float x0 = left_of(x);
        const float x1 = left_of(x + 1);
        p.uvs.resize(2);
        for (const vec3 &at :
             { vec3{ x0, -3.0f, -3.0f }, vec3{ x1, -3.0f, -3.0f }, vec3{ x1, 3.0f, -3.0f }, vec3{ x0, 3.0f, -3.0f } })
        {
            p.positions.push_back(at);
            p.normals.push_back(normalize(vec3{ 0.3f * at.x, 0.2f * at.y, 1.0f }));
            p.tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
            p.uvs[0].emplace_back(at.x * 0.7f, at.y * 0.7f);
            p.uvs[1].emplace_back(0.5f + (at.x * 0.1f), 0.5f + (at.y * 0.1f));
            if (owner.at(x) % 3 == 0)
            {
                p.colors.push_back({ 60000, static_cast<uint16_t>(20000 + (x * 300)), 30000, 65535 });
            }
        }
        for (const uint32_t corner : { 0U, 1U, 2U, 0U, 2U, 3U })
        {
            p.indices.push_back(first + corner);
        }
    }
    for (prep::PreparedPrimitive &p : columns)
    {
        ASSERT_TRUE(!p.positions.empty());
        scene.meshes.push_back(mesh_of(std::move(p)));
    }
    scene.environments.push_back(sky_environment());
    scene.brdf_table = prepared_brdf();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const frame::Style style : { frame::Style::Pbr, frame::Style::Unlit, frame::Style::Solid })
    {
        // Renders materials [first, end).
        const auto image_of = [&](uint32_t first, uint32_t end)
        {
            frame::FrameDesc f = frame_of(width, height);
            f.look.style = style;
            f.look.environment = 0;
            for (uint32_t m = first; m < end; ++m)
            {
                add_draw(f, m, m, identity());
            }
            f.lights.push_back(directional({ 0.2f, -0.3f, -1.0f }, 2.0f));
            f.lights.push_back(ambient(0.4f));
            return bytes_of(cpu->render(f));
        };
        const std::vector<uint8_t> mixed = image_of(0, count);
        for (uint32_t m = 0; m < count; ++m)
        {
            const std::vector<uint8_t> alone = image_of(m, m + 1);
            for (size_t i = 0; i < mixed.size(); ++i)
            {
                const size_t x = (i / 4) % width;
                if (owner.at(x) == m && mixed[i] != alone[i])
                {
                    ASSERT_FAIL(
                        "style " + std::to_string(static_cast<int>(style)) + " material " + std::to_string(m) + " at " +
                        std::to_string(x) + "," + std::to_string(i / 4 / width)
                    );
                }
            }
        }
    }
}

namespace
{
    // `f` over the material scene gives the same bytes at 1, 3 and 16 threads and at the baseline
    // level.
    void expect_threads_and_levels(const frame::FrameDesc &f)
    {
        const prep::PreparedScene scene = material_scene();
        std::vector<uint8_t> reference;
        for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
        {
            platform::ThreadPool pool(threads);
            const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
            upload(*cpu, scene);
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            if (reference.empty())
            {
                reference = image;
            }
            ASSERT_TRUE(image == reference);
            ASSERT_TRUE(bytes_of(cpu->render(f)) == reference);
        }
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
        upload(*baseline, scene);
        const std::vector<uint8_t> low = bytes_of(baseline->render(f));
        ASSERT_TRUE(low == reference);
    }
} // namespace

TEST(cpu_shading, material_threads_and_levels)
{
    expect_threads_and_levels(material_frame(211, 137));
}

// The Solid and Unlit styles, as material_threads_and_levels checks PBR.
TEST(cpu_shading, style_threads_and_levels)
{
    frame::FrameDesc f = material_frame(211, 137);
    f.look.style = frame::Style::Solid;
    expect_threads_and_levels(f);
    f.look.solid_lighting = frame::SolidLighting::Matcap;
    expect_threads_and_levels(f);
    f.look.style = frame::Style::Unlit;
    expect_threads_and_levels(f);
}

// The material scene against the GPU backend, within the limits gpu_agreement explains.
TEST(cpu_shading, material_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene = material_scene();
    for (prep::Sampler &sampler : scene.samplers)
    {
        sampler.anisotropy = 1.0f;
    }
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    const frame::FrameDesc f = material_frame(width, height);
    const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
    const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
    const parity::DiffStats stats =
        parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
    constexpr parity::Limits limits{ .mean = 0.4, .p99 = 3.0, .share = parity::PARITY_LIMITS.share };
    if (!parity::within(stats, limits))
    {
        ASSERT_FAIL(
            "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
            std::to_string(stats.share)
        );
    }
}

namespace
{
    // The material scene's normal-mapped sphere with vertex colors, drawn as two nodes, and a blend
    // quad in front of them.
    prep::PreparedScene style_scene()
    {
        prep::PreparedScene scene = material_scene();
        prep::PreparedPrimitive &sphere = scene.meshes[0].primitives[0];
        for (const vec3 &n : sphere.normals)
        {
            const auto unorm = [](float v)
            { return static_cast<uint16_t>(std::lround((0.5f + (0.5f * v)) * 65535.0f)); };
            sphere.colors.push_back({ unorm(n.x), unorm(n.y), unorm(n.z), 65535 });
        }
        prep::Material glass = material({ 0.3f, 0.6f, 0.9f }, 0.0f, 0.2f);
        glass.base_color.w = 0.45f;
        glass.alpha_class = prep::AlphaClass::Blend;
        scene.materials.push_back(glass);
        return scene;
    }

    // style_scene's draws, its blend quad with material `glass`.
    frame::FrameDesc style_frame(uint32_t width, uint32_t height, uint32_t glass)
    {
        frame::FrameDesc f = busy_frame(width, height);
        f.draws.clear();
        f.instances.clear();
        f.instance_nodes.clear();
        add_draw(
            f, 0, 0,
            rows_of({ { { 1.0f, 0.0f, 0.0f, -1.1f }, { 0.0f, 1.0f, 0.0f, 0.2f }, { 0.0f, 0.0f, 1.0f, -4.0f } } })
        );
        add_draw(
            f, 0, 0,
            rows_of({ { { 0.8f, 0.0f, 0.0f, 1.1f }, { 0.0f, 0.8f, 0.0f, -0.3f }, { 0.0f, 0.0f, 0.8f, -3.6f } } })
        );
        add_draw(
            f, 1, glass,
            rows_of({ { { 1.2f, 0.0f, 0.0f, 0.3f }, { 0.0f, 0.8f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, -2.5f } } })
        );
        f.draws.back().draw_class = frame::DrawClass::Blend;
        f.instance_nodes = { 3, 11, 5 };
        f.lights.push_back(ambient(0.3f));
        return f;
    }
} // namespace

// The Solid and Unlit styles, flat shading and textures off against the GPU backend, within the
// parity limits.
TEST(cpu_shading, style_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene = style_scene();
    for (prep::Sampler &sampler : scene.samplers)
    {
        sampler.anisotropy = 1.0f;
    }
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    const auto glass = static_cast<uint32_t>(scene.materials.size() - 1);
    std::vector<std::pair<std::string, frame::FrameDesc>> cases;
    for (const frame::SolidLighting lighting : { frame::SolidLighting::Studio, frame::SolidLighting::Matcap })
    {
        for (const frame::SolidColor color :
             { frame::SolidColor::Material, frame::SolidColor::Neutral, frame::SolidColor::Random })
        {
            frame::FrameDesc f = style_frame(width, height, glass);
            f.look.style = frame::Style::Solid;
            f.look.solid_lighting = lighting;
            f.look.solid_color = color;
            cases.emplace_back(
                "solid " + std::to_string(static_cast<int>(lighting)) + " " + std::to_string(static_cast<int>(color)), f
            );
        }
    }
    frame::FrameDesc f = style_frame(width, height, glass);
    f.look.style = frame::Style::Unlit;
    cases.emplace_back("unlit", f);
    f.look.style = frame::Style::Pbr;
    f.look.flat_shading = true;
    cases.emplace_back("flat", f);
    f.look.style = frame::Style::Solid;
    cases.emplace_back("flat solid", f);
    f.look.style = frame::Style::Pbr;
    f.look.flat_shading = false;
    f.look.textures = false;
    cases.emplace_back("textures off", f);
    for (const auto &[name, frame] : cases)
    {
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(frame));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(frame));
        const parity::DiffStats stats =
            parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                name + ": mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}

namespace
{
    // The edge masks of triangles that come in pairs (a, b, c), (a, c, d) from quads, whose shared
    // a-c edge is a diagonal, as sphere() and quad() make them.
    void quad_masks(prep::PreparedPrimitive &p)
    {
        p.edge_masks.clear();
        for (size_t t = 0; t < p.indices.size() / 3; ++t)
        {
            p.edge_masks.push_back(t % 2 == 0 ? 0b011 : 0b110);
        }
    }
} // namespace

// Edges at widths 1 and 3 at supersample 1 and 2, the back-face highlight and each inspection view
// against the GPU backend, within the parity limits: style_scene's normal-mapped sphere and blend
// square, with a single-sided square seen from behind and a square without UVs.
TEST(cpu_shading, overlay_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene = style_scene();
    for (prep::Sampler &sampler : scene.samplers)
    {
        sampler.anisotropy = 1.0f;
    }
    for (prep::PreparedMesh &mesh : scene.meshes)
    {
        quad_masks(mesh.primitives[0]);
    }
    prep::PreparedPrimitive bare = scene.meshes[1].primitives[0];
    bare.uvs.clear();
    bare.tangents.clear();
    scene.meshes.push_back(mesh_of(bare));
    prep::Material single = material({ 0.4f, 0.7f, 0.3f }, 0.0f, 0.5f);
    single.double_sided = false;
    scene.materials.push_back(single);
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    const auto glass = static_cast<uint32_t>(scene.materials.size() - 2);
    frame::FrameDesc base = style_frame(width, height, glass);
    base.look.back_faces = frame::BackFaces::Shown;
    base.look.edge_color = { 0.9f, 0.85f, 0.1f };
    // Turned half a turn about Y, so the eye sees its back.
    add_draw(
        base, 1, glass + 1,
        rows_of({ { { -0.5f, 0.0f, 0.0f, -1.4f }, { 0.0f, 0.5f, 0.0f, -0.9f }, { 0.0f, 0.0f, -0.5f, -3.0f } } })
    );
    add_draw(
        base, 2, 4,
        rows_of({ { { 0.4f, 0.0f, 0.0f, 1.5f }, { 0.0f, 0.4f, 0.0f, -1.0f }, { 0.0f, 0.0f, 0.4f, -3.0f } } })
    );
    struct Case
    {
        std::string name;
        frame::FrameDesc frame;
        parity::Limits limits = parity::PARITY_LIMITS;
    };
    std::vector<Case> cases;
    for (const uint32_t factor : { 1U, 2U })
    {
        for (const float line : { 1.0f, 3.0f })
        {
            frame::FrameDesc f = base;
            f.look.edges = true;
            f.look.line_width = line;
            f.view.supersample = factor;
            f.view.render_width = width * factor;
            f.view.render_height = height * factor;
            cases.push_back({ "edges " + std::to_string(line) + " at " + std::to_string(factor), f });
        }
    }
    frame::FrameDesc f = base;
    f.look.back_faces = frame::BackFaces::Highlighted;
    cases.push_back({ "highlight", f });
    // frame::Runtime draws blend materials as opaque under a view.
    f = base;
    f.draws[2].draw_class = frame::DrawClass::Opaque;
    // The views show the sphere's textures with no lighting to soften them, so they take
    // material_gpu_agreement's limits for the texture units' filter rounding.
    constexpr parity::Limits textured{ .mean = 0.4, .p99 = 3.0, .share = parity::PARITY_LIMITS.share };
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        f.look.inspect = view;
        cases.push_back({ "view " + std::to_string(static_cast<int>(view)), f, textured });
    }
    for (const auto &[name, frame, limits] : cases)
    {
        const uint32_t w = frame.view.output_width;
        const uint32_t h = frame.view.output_height;
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(frame));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(frame));
        const parity::DiffStats stats = parity::compare({ w, h, on_cpu.data() }, { w, h, on_gpu.data() }, nullptr);
        if (!parity::within(stats, limits))
        {
            ASSERT_FAIL(
                name + ": mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}

namespace
{
    // style_scene with a cloud of colored points, segments of which one crosses the near plane,
    // and Wireframe edge bits on its meshes' outlines.
    prep::PreparedScene points_lines_scene()
    {
        prep::PreparedScene scene = style_scene();
        for (prep::Sampler &sampler : scene.samplers)
        {
            sampler.anisotropy = 1.0f;
        }
        for (prep::PreparedMesh &mesh : scene.meshes)
        {
            quad_masks(mesh.primitives[0]);
            for (uint8_t &mask : mesh.primitives[0].edge_masks)
            {
                mask = static_cast<uint8_t>(mask | (mask << 3U));
            }
        }
        prep::PreparedPrimitive cloud;
        cloud.topology = scene::Topology::Points;
        for (uint32_t i = 0; i < 400; ++i)
        {
            const float a = static_cast<float>(i) * 2.39996f;
            const float r = 0.05f * std::sqrt(static_cast<float>(i));
            cloud.positions.emplace_back(r * std::cos(a), r * std::sin(a), 0.3f * std::sin(a * 3.0f));
            const auto unorm = [](float v) { return static_cast<uint16_t>(std::lround(v * 65535.0f)); };
            cloud.colors.push_back({ unorm(0.5f + (0.5f * std::cos(a))), unorm(0.5f + (0.5f * std::sin(a))),
                                     unorm(0.6f), 65535 });
        }
        scene.meshes.push_back(mesh_of(cloud));
        prep::PreparedPrimitive segments;
        segments.topology = scene::Topology::Lines;
        segments.positions = { { -1.5f, -1.0f, -3.0f }, { 1.5f, -0.6f, -5.0f }, { -1.2f, 1.0f, -4.0f },
                               { 1.4f, 0.9f, -2.5f },   { 0.6f, -0.5f, -2.0f }, { 0.8f, -0.7f, 1.0f } };
        segments.indices = { 0, 1, 2, 3, 4, 5 };
        segments.colors = { { 65535, 0, 0, 65535 },     { 0, 0, 65535, 65535 },     { 0, 65535, 0, 65535 },
                            { 65535, 65535, 0, 65535 }, { 0, 65535, 65535, 65535 }, { 65535, 0, 65535, 65535 } };
        scene.meshes.push_back(mesh_of(segments));
        return scene;
    }

    void add_element_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        const frame::InstanceTransform &instance,
        frame::DrawClass draw_class,
        float size,
        frame::PointShape shape = frame::PointShape::Circle
    )
    {
        add_draw(f, mesh, 0, instance);
        f.draws.back().draw_class = draw_class;
        f.draws.back().size = size;
        f.draws.back().point_shape = shape;
    }
} // namespace

// Circle and sphere points, segments with one crossing the near plane, and a Wireframe frame of
// style_scene's polygon meshes, under every style and view at supersample 1 and 2, against the GPU
// backend within the parity limits.
TEST(cpu_shading, points_lines_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    const prep::PreparedScene scene = points_lines_scene();
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    const auto glass = static_cast<uint32_t>(scene.materials.size() - 1);
    const auto cloud = static_cast<uint32_t>(scene.meshes.size() - 2);
    frame::FrameDesc base = style_frame(width, height, glass);
    add_element_draw(
        base, cloud,
        rows_of({ { { 1.0f, 0.0f, 0.0f, -0.4f }, { 0.0f, 1.0f, 0.0f, 0.3f }, { 0.0f, 0.0f, 1.0f, -2.5f } } }),
        frame::DrawClass::Points, 4.0f
    );
    add_element_draw(
        base, cloud,
        rows_of({ { { 1.0f, 0.0f, 0.0f, 0.5f }, { 0.0f, 1.0f, 0.0f, -0.2f }, { 0.0f, 0.0f, 1.0f, -3.0f } } }),
        frame::DrawClass::Points, 9.0f, frame::PointShape::Sphere
    );
    add_element_draw(
        base, cloud + 1,
        rows_of({ { { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, 0.0f } } }),
        frame::DrawClass::Lines, 3.0f
    );
    struct Case
    {
        std::string name;
        frame::FrameDesc frame;
        parity::Limits limits = parity::PARITY_LIMITS;
    };
    // The views show the sphere's textures with no lighting to soften them, so they take
    // material_gpu_agreement's limits for the texture units' filter rounding.
    constexpr parity::Limits textured{ .mean = 0.4, .p99 = 3.0, .share = parity::PARITY_LIMITS.share };
    std::vector<Case> cases;
    for (const uint32_t factor : { 1U, 2U })
    {
        frame::FrameDesc f = base;
        f.view.supersample = factor;
        f.view.render_width = width * factor;
        f.view.render_height = height * factor;
        const std::string at = " at " + std::to_string(factor);
        cases.push_back({ "pbr" + at, f });
        f.look.style = frame::Style::Solid;
        cases.push_back({ "solid studio" + at, f });
        f.look.solid_lighting = frame::SolidLighting::Matcap;
        cases.push_back({ "solid matcap" + at, f });
        f.look.style = frame::Style::Unlit;
        cases.push_back({ "unlit" + at, f });
        f.look.style = frame::Style::Wireframe;
        f.look.wire_color = { 0.9f, 0.85f, 0.1f };
        for (const float line : { 1.0f, 3.0f })
        {
            f.look.line_width = line;
            cases.push_back({ "wireframe " + std::to_string(line) + at, f });
        }
        f.look.style = frame::Style::Pbr;
        f.look.line_width = 1.0f;
        // frame::Runtime draws blend materials as opaque under a view.
        f.draws[2].draw_class = frame::DrawClass::Opaque;
        for (const frame::Inspect view :
             { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
        {
            f.look.inspect = view;
            cases.push_back({ "view " + std::to_string(static_cast<int>(view)) + at, f, textured });
        }
    }
    for (const auto &[name, frame, limits] : cases)
    {
        const uint32_t w = frame.view.output_width;
        const uint32_t h = frame.view.output_height;
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(frame));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(frame));
        const parity::DiffStats stats = parity::compare({ w, h, on_cpu.data() }, { w, h, on_gpu.data() }, nullptr);
        if (!parity::within(stats, limits))
        {
            ASSERT_FAIL(
                name + ": mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}

// A masked pixel that passes shades as the same material drawn opaque, to the byte: the mask
// decides coverage only. Pixels it removes show the background.
TEST(cpu_shading, masked_pixels_shade_as_opaque)
{
    constexpr uint32_t size = 64;
    // Colors that vary over the image, alpha a disc around its center in every level.
    prep::PreparedImage image = rgba8_image(
        size, 7,
        [](uint32_t k, uint32_t x, uint32_t y)
        {
            const auto s = static_cast<double>(size >> k);
            const double u = (x + 0.5) / s;
            const double v = (y + 0.5) / s;
            const bool inside = std::hypot(u - 0.5, v - 0.5) < 0.35;
            return Pixel{ static_cast<uint8_t>(64 + (x * 2)), static_cast<uint8_t>(200 - y),
                          static_cast<uint8_t>(((x / 4) + (y / 4)) % 2 == 0 ? 220 : 40),
                          static_cast<uint8_t>(inside ? 255 : 0) };
        }
    );
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-3.0f, 1.0f, {}, 0.5f)));
    scene.images.push_back(image);
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });
    prep::Material opaque = material({ 0.9f, 0.9f, 0.9f }, 0.2f, 0.5f);
    opaque.base_color_texture.texture = 0;
    opaque.opacity_source = prep::OpacitySource::ColorAlpha;
    prep::Material masked = opaque;
    masked.alpha_class = prep::AlphaClass::Mask;
    scene.materials = { opaque, masked };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);

    // Turned about y around its center, so the barycentrics are perspective-correct.
    const float c = std::cos(0.5f);
    const float sn = std::sin(0.5f);
    const frame::InstanceTransform turned =
        rows_of({ { { c, 0.0f, sn, 3.0f * sn }, { 0.0f, 1.0f, 0.0f, 0.0f }, { -sn, 0.0f, c, (3.0f * c) - 3.0f } } });
    std::array<std::vector<uint8_t>, 2> images;
    for (uint32_t m = 0; m < 2; ++m)
    {
        frame::FrameDesc f = frame_of(96, 80);
        f.lights.push_back(directional({ 0.3f, -0.4f, -1.0f }, 3.0f));
        f.lights.push_back(ambient(0.2f));
        add_draw(f, 0, m, turned);
        f.draws.back().draw_class = m == 0 ? frame::DrawClass::Opaque : frame::DrawClass::Mask;
        images.at(m) = bytes_of(cpu->render(f));
    }
    size_t kept = 0;
    size_t removed = 0;
    for (size_t i = 0; i < images[0].size(); i += 4)
    {
        const bool same = std::equal(
            images[0].begin() + static_cast<ptrdiff_t>(i), images[0].begin() + static_cast<ptrdiff_t>(i + 4),
            images[1].begin() + static_cast<ptrdiff_t>(i)
        );
        const bool background = images[1][i] == 0 && images[1][i + 1] == 0 && images[1][i + 2] == 0;
        ASSERT_TRUE(same || background);
        const bool covered = images[0][i] != 0 || images[0][i + 1] != 0 || images[0][i + 2] != 0;
        kept += covered && same ? 1U : 0U;
        removed += covered && !same ? 1U : 0U;
    }
    ASSERT_TRUE(kept > 500);
    ASSERT_TRUE(removed > 500);
}

// The opacity slot's texture is checked at upload like the others.
TEST(cpu_shading, upload_checks_opacity_texture)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(-3.0f, 1.0f, {}, 0.5f)));
    prep::Material m = material({ 1.0f, 1.0f, 1.0f }, 0.0f, 1.0f);
    m.alpha_class = prep::AlphaClass::Mask;
    m.opacity_source = prep::OpacitySource::OpacityTexture;
    m.opacity_texture.texture = 0;
    scene.materials.push_back(m);
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    platform::Progress progress;
    bool rejected = false;
    try
    {
        cpu->upload(scene, progress);
    }
    catch (const std::out_of_range &)
    {
        rejected = true;
    }
    ASSERT_TRUE(rejected);
}

namespace
{
    // Fits light `index`'s map to `bounds` for a frame whose eye is the world origin.
    void add_shadow_map(frame::FrameDesc &f, uint32_t index, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(index);
        const scene::dvec3 at = scene::dvec3{ static_cast<double>(l.position.x), static_cast<double>(l.position.y),
                                              static_cast<double>(l.position.z) } -
                                bounds.center;
        const frame::ShadowLight placed{ l.type, at,
                                         normalize(scene::dvec3{ static_cast<double>(l.direction.x),
                                                                 static_cast<double>(l.direction.y),
                                                                 static_cast<double>(l.direction.z) }),
                                         static_cast<double>(l.outer_cone) };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = index;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
    }
} // namespace

// Shadows from every map kind, a masked caster and the ground catcher against the GPU backend.
TEST(cpu_shading, shadow_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    // Alpha is a disc of holes on a grid, in every level.
    constexpr uint32_t size = 64;
    prep::PreparedImage holes = rgba8_image(
        size, 7,
        [](uint32_t k, uint32_t x, uint32_t y)
        {
            const auto s = static_cast<double>(size >> k);
            const double u = std::fmod(4.0 * (x + 0.5) / s, 1.0);
            const double v = std::fmod(4.0 * (y + 0.5) / s, 1.0);
            const bool hole = std::hypot(u - 0.5, v - 0.5) < 0.3;
            return Pixel{ 200, 180, 160, static_cast<uint8_t>(hole ? 0 : 255) };
        }
    );
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(quad(0.0f, 4.0f)));
    scene.meshes.push_back(mesh_of(sphere(24, 48)));
    scene.meshes.push_back(mesh_of(quad(0.0f, 0.8f, {}, 0.625f)));
    scene.images.push_back(holes);
    scene.samplers.emplace_back();
    scene.samplers.back().anisotropy = 1.0f;
    scene.textures.push_back({ 0, 0 });
    prep::Material screen = material({ 0.9f, 0.9f, 0.9f }, 0.0f, 0.6f);
    screen.base_color_texture.texture = 0;
    screen.opacity_source = prep::OpacitySource::ColorAlpha;
    screen.alpha_class = prep::AlphaClass::Mask;
    scene.materials = { material({ 0.7f, 0.7f, 0.7f }, 0.0f, 0.8f), material({ 0.8f, 0.3f, 0.2f }, 0.0f, 0.4f),
                        screen };
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);

    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    frame::FrameDesc f = frame_of(width, height);
    // Display 0.5 encodes to 127.5 codes, a rounding tie the drivers break either way.
    f.look.background_colors = { vec3{ 0.45f, 0.45f, 0.45f }, vec3{ 0.45f, 0.45f, 0.45f } };
    // A back wall, a sphere and a screen with holes standing on the ground at y = -1.
    add_draw(
        f, 0, 0, rows_of({ { { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f, -9.0f } } })
    );
    add_draw(
        f, 1, 1, rows_of({ { { 0.5f, 0.0f, 0.0f, -1.2f }, { 0.0f, 0.5f, 0.0f, -0.4f }, { 0.0f, 0.0f, 0.5f, -5.0f } } })
    );
    add_draw(
        f, 2, 2, rows_of({ { { 1.0f, 0.0f, 0.0f, 1.2f }, { 0.0f, 1.0f, 0.0f, -0.1f }, { 0.0f, 0.0f, 1.0f, -5.5f } } })
    );
    f.draws.back().draw_class = frame::DrawClass::Mask;
    prep::WorldBounds bounds;
    bounds.min = { -4.0, -1.0, -9.0 };
    bounds.max = { 4.0, 3.0, -4.5 };
    bounds.center = (bounds.min + bounds.max) * 0.5;
    bounds.radius = length(bounds.max - bounds.min) * 0.5;
    f.shadow_anchor = bounds.center;
    f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                          static_cast<float>(-bounds.center.z) };
    f.ground.on = true;
    f.ground.center = { 0.0f, -1.0f, -6.75f };
    f.ground.half_extent = static_cast<float>(4.0 * bounds.radius);

    frame::Light spot;
    spot.type = frame::LightType::Spot;
    spot.radiance = { 6.0f, 6.0f, 6.0f };
    spot.position = { -1.0f, 2.5f, -5.5f };
    spot.direction = { 0.0f, -1.0f, 0.0f };
    spot.range = std::numeric_limits<float>::infinity();
    spot.inner_cone = 0.6f;
    spot.outer_cone = static_cast<float>(PI / 4.0);
    frame::Light point;
    point.radiance = { 12.0f, 12.0f, 12.0f };
    point.position = { 2.5f, 1.0f, -4.0f };
    point.range = std::numeric_limits<float>::infinity();
    f.lights = { directional({ 0.4f, -1.0f, -0.3f }, 1.5f), spot, point, ambient(0.15f) };
    f.look.shadows = true;
    for (uint32_t i = 0; i < 3; ++i)
    {
        add_shadow_map(f, i, bounds);
    }

    const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
    const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
    const parity::DiffStats stats =
        parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
    if (!parity::within(stats, parity::PARITY_LIMITS))
    {
        ASSERT_FAIL(
            "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
            std::to_string(stats.share)
        );
    }
}

namespace
{
    // A rectangle with corners c, c + u, c + u + v and c + v, facing along u x v.
    prep::PreparedPrimitive panel(vec3 c, vec3 u, vec3 v)
    {
        prep::PreparedPrimitive p;
        p.positions = { c, c + u, c + u + v, c + v };
        p.normals.assign(4, normalize(cross(u, v)));
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // An axis-aligned box from `low` to `high` with outward faces.
    prep::PreparedPrimitive box(vec3 low, vec3 high)
    {
        const vec3 d = high - low;
        const vec3 x{ d.x, 0.0f, 0.0f };
        const vec3 y{ 0.0f, d.y, 0.0f };
        const vec3 z{ 0.0f, 0.0f, d.z };
        prep::PreparedPrimitive out;
        for (const prep::PreparedPrimitive &face : { panel(low, y, x), panel(low + z, x, y), panel(low, z, y),
                                                     panel(low + x, y, z), panel(low, x, z), panel(low + y, z, x) })
        {
            const auto first = static_cast<uint32_t>(out.positions.size());
            out.positions.insert(out.positions.end(), face.positions.begin(), face.positions.end());
            out.normals.insert(out.normals.end(), face.normals.begin(), face.normals.end());
            for (const uint32_t index : face.indices)
            {
                out.indices.push_back(first + index);
            }
        }
        return out;
    }

    // An environment of constant radiance, so AO is the only variation of its light.
    void light_by_white_environment(prep::PreparedScene &scene, frame::FrameDesc &f)
    {
        static const prep::Environment env =
            prepared_environment(32, [](const DVec &) { return DVec{ 0.4, 0.4, 0.4 }; });
        scene.environments = { env };
        scene.brdf_table = prepared_brdf();
        f.look.environment = 0;
    }

    // frame_of turned down by `pitch` radians, with AO on at a world radius of 0.25.
    frame::FrameDesc ao_frame(uint32_t width, uint32_t height, float pitch)
    {
        frame::FrameDesc f = frame_of(width, height);
        const float c = std::cos(pitch);
        const float s = std::sin(pitch);
        f.view.view.m[1][1] = c;
        f.view.view.m[2][1] = -s;
        f.view.view.m[1][2] = s;
        f.view.view.m[2][2] = c;
        f.view.inverse_view.m[1][1] = c;
        f.view.inverse_view.m[1][2] = -s;
        f.view.inverse_view.m[2][1] = s;
        f.view.inverse_view.m[2][2] = c;
        f.look.ao = true;
        f.ao_radius = 0.25f;
        return f;
    }
} // namespace

// A crease and a box on the ground with AO on against the GPU backend, within the parity limits.
TEST(cpu_shading, ao_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;

    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    std::vector<std::pair<prep::PreparedScene, frame::FrameDesc>> cases;
    {
        // The floor at y = -1.5 up to a wall at z = -6 that faces the eye.
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(panel({ -6.0f, -1.5f, 0.0f }, { 12.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, -6.0f })));
        scene.meshes.push_back(mesh_of(panel({ -6.0f, -1.5f, -6.0f }, { 12.0f, 0.0f, 0.0f }, { 0.0f, 4.5f, 0.0f })));
        scene.materials.push_back(material({ 0.8f, 0.8f, 0.8f }, 0.0f, 0.7f));
        frame::FrameDesc f = ao_frame(width, height, 0.5f);
        add_draw(f, 0, 0, identity());
        add_draw(f, 1, 0, identity());
        light_by_white_environment(scene, f);
        cases.emplace_back(std::move(scene), f);
    }
    {
        // A unit box standing on the ground catcher, lit by the environment alone.
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(box({ -0.5f, -1.5f, -4.5f }, { 0.5f, -0.5f, -3.5f })));
        scene.materials.push_back(material({ 0.7f, 0.5f, 0.4f }, 0.0f, 0.6f));
        frame::FrameDesc f = ao_frame(width, height, 0.4f);
        f.look.background_colors = { vec3{ 0.45f, 0.45f, 0.45f }, vec3{ 0.45f, 0.45f, 0.45f } };
        f.ground.on = true;
        f.ground.center = { 0.0f, -1.5f, -4.0f };
        f.ground.half_extent = 20.0f;
        add_draw(f, 0, 0, identity());
        light_by_white_environment(scene, f);
        cases.emplace_back(std::move(scene), f);
    }
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    for (const auto &[scene, f] : cases)
    {
        upload(*cpu, scene);
        upload(*gpu, scene);
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
        const parity::DiffStats stats =
            parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}

// Supersampling and FXAA against the GPU backend: a turned square and the material scene at factors
// 1 to 3 with FXAA off and on, within the limits gpu_agreement explains for the material scene and
// the parity limits for the square.
TEST(cpu_shading, aa_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;

    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;
    struct Case
    {
        prep::PreparedScene scene;
        frame::FrameDesc frame;
        parity::Limits limits;
    };
    std::vector<Case> cases;
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(quad(0.0f, 1.0f)));
        scene.materials.push_back(material({ 0.9f, 0.85f, 0.8f }, 0.0f, 0.5f));
        frame::FrameDesc f = frame_of(width, height);
        // Off the rounding ties of 8-bit codes (0.1 is 25.5), which the backends may break apart.
        f.look.background_colors = { vec3{ 0.11f, 0.12f, 0.2f }, vec3{ 0.11f, 0.12f, 0.2f } };
        add_draw(
            f, 0, 0,
            rows_of({ { { 0.955f, -0.296f, 0.0f, 0.1f }, { 0.296f, 0.955f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, -3.0f } } }
            )
        );
        f.lights.push_back(directional({ 0.2f, -0.3f, -1.0f }, 2.0f));
        cases.push_back({ std::move(scene), f, parity::PARITY_LIMITS });
    }
    {
        prep::PreparedScene scene = material_scene();
        for (prep::Sampler &sampler : scene.samplers)
        {
            sampler.anisotropy = 1.0f;
        }
        cases.push_back({ std::move(scene), material_frame(width, height),
                          parity::Limits{ .mean = 0.4, .p99 = 3.0, .share = parity::PARITY_LIMITS.share } });
    }
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    for (const Case &c : cases)
    {
        upload(*cpu, c.scene);
        upload(*gpu, c.scene);
        for (const uint32_t factor : { 1U, 2U, 3U, 4U })
        {
            for (const bool fxaa : { false, true })
            {
                frame::FrameDesc f = c.frame;
                f.view.supersample = factor;
                f.view.render_width = width * factor;
                f.view.render_height = height * factor;
                f.look.fxaa = fxaa;
                const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
                const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
                const parity::DiffStats stats =
                    parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
                if (!parity::within(stats, c.limits))
                {
                    ASSERT_FAIL(
                        "factor " + std::to_string(factor) + (fxaa ? " with FXAA" : "") + ": mean " +
                        std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                        std::to_string(stats.share)
                    );
                }
            }
        }
    }
}
