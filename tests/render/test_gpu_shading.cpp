#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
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
#include "src/render/image.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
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

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr double PI = std::numbers::pi;

    D3 add(const D3 &a, const D3 &b)
    {
        return { a[0] + b[0], a[1] + b[1], a[2] + b[2] };
    }
    D3 sub(const D3 &a, const D3 &b)
    {
        return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
    }
    D3 scale(const D3 &a, double s)
    {
        return { a[0] * s, a[1] * s, a[2] * s };
    }
    double dot3(const D3 &a, const D3 &b)
    {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    }
    D3 cross3(const D3 &a, const D3 &b)
    {
        return { (a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0]) };
    }
    D3 unit(const D3 &a)
    {
        return scale(a, 1.0 / std::sqrt(dot3(a, a)));
    }
    D3 widen(const vec3 &v)
    {
        return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
    }
    vec3 narrow(const D3 &v)
    {
        return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
    }

    std::unique_ptr<render::Backend> gpu_backend()
    {
        render::GpuOptions options;
        const char *selector = std::getenv("RASTERMINAL_GPU_DEVICE"); // NOLINT(concurrency-mt-unsafe)
        options.device = selector != nullptr ? selector : "0";
        platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason> made =
            render::create_gpu_backend(options);
        if (!made)
        {
            const char *require = std::getenv("RASTERMINAL_REQUIRE_GPU"); // NOLINT(concurrency-mt-unsafe)
            const std::string reason = "no GPU backend: " + made.error().message;
            if (require != nullptr && std::string_view(require) == "1")
            {
                ASSERT_FAIL(reason);
            }
            SKIP(reason);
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

    // The eye at the origin looking down -Z over a black background, without tone mapping, so a
    // pixel shows its radiance clamped to 1.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, std::optional<float> orthographic = std::nullopt)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(*orthographic, aspect, ZNEAR, 100.0f)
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

    // Rows of a 3x4 transform.
    using Rows = std::array<std::array<double, 4>, 3>;

    constexpr Rows IDENTITY = { { { 1.0, 0.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0, 0.0 } } };

    frame::InstanceTransform instance_of(const Rows &rows)
    {
        frame::InstanceTransform t;
        for (size_t r = 0; r < 3; ++r)
        {
            t.rows.at(r) = { static_cast<float>(rows.at(r)[0]), static_cast<float>(rows.at(r)[1]),
                             static_cast<float>(rows.at(r)[2]), static_cast<float>(rows.at(r)[3]) };
        }
        return t;
    }

    void add_draw(frame::FrameDesc &f, uint32_t mesh, const Rows &rows = IDENTITY, bool flip_winding = false)
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.cull_back = true;
        draw.flip_winding = flip_winding;
        f.draws.push_back(draw);
        f.instances.push_back(instance_of(rows));
        f.instance_nodes.push_back(0);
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
            const uint8_t *row = image.pixels + (y * image.stride);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
    }

    double decoded(uint8_t code)
    {
        return ref::srgb_decode(code / 255.0);
    }

    // Fails unless every channel's code is within `tolerance` of the linear value's code.
    void
    expect_codes(const Pixels &image, uint32_t x, uint32_t y, const D3 &linear, int tolerance, std::string_view what)
    {
        const Pixel p = image.at(x, y);
        for (size_t c = 0; c < 3; ++c)
        {
            const int want = code_of(linear.at(c));
            if (std::abs(static_cast<int>(p.at(c)) - want) > tolerance)
            {
                ASSERT_FAIL(
                    std::string(what) + ": pixel " + std::to_string(x) + "," + std::to_string(y) + " channel " +
                    std::to_string(c) + " is " + std::to_string(p.at(c)) + ", want " + std::to_string(want) + " (" +
                    std::to_string(linear.at(c)) + ")"
                );
            }
        }
    }

    // The camera-space ray through a pixel center: through the eye for perspective views, along
    // -Z for orthographic ones.
    struct Ray
    {
        D3 origin;
        D3 direction; // unit
    };

    D3 unproject(const frame::View &view, double x, double y, double z)
    {
        const std::array<double, 4> ndc = { x, y, z, 1.0 };
        std::array<double, 4> p{};
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                p.at(r) += static_cast<double>(view.inverse_projection.m[c][r]) * ndc.at(c);
            }
        }
        return { p[0] / p[3], p[1] / p[3], p[2] / p[3] };
    }

    Ray ray_at(const frame::View &view, uint32_t px, uint32_t py)
    {
        const double x = ((2.0 * (px + 0.5)) / view.render_width) - 1.0;
        const double y = 1.0 - ((2.0 * (py + 0.5)) / view.render_height);
        // Reverse-Z: NDC depth 1 is the near plane.
        const D3 front = unproject(view, x, y, 1.0);
        const D3 behind = unproject(view, x, y, 0.5);
        return { front, unit(sub(behind, front)) };
    }

    // Where the ray meets the plane through `point` with normal `n`.
    D3 hit_plane(const Ray &ray, const D3 &point, const D3 &n)
    {
        const double t = dot3(n, sub(point, ray.origin)) / dot3(n, ray.direction);
        return add(ray.origin, scale(ray.direction, t));
    }

    // Render pixel position of a camera-space point, x right and y down.
    std::array<double, 2> to_pixel(const frame::View &view, const D3 &p)
    {
        const vec4 clip = view.projection *
                          vec4{ static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]), 1.0f };
        const double x = static_cast<double>(clip.x) / static_cast<double>(clip.w);
        const double y = static_cast<double>(clip.y) / static_cast<double>(clip.w);
        return { (x + 1.0) * 0.5 * view.render_width, (1.0 - y) * 0.5 * view.render_height };
    }

    // Signed distance in pixels of a pixel center from the triangle's edges, positive inside.
    double inside_by(const frame::View &view, const std::array<D3, 3> &camera, double px, double py)
    {
        std::array<std::array<double, 2>, 3> s{};
        for (size_t i = 0; i < 3; ++i)
        {
            s.at(i) = to_pixel(view, camera.at(i));
        }
        const double area = ((s[1][0] - s[0][0]) * (s[2][1] - s[0][1])) - ((s[2][0] - s[0][0]) * (s[1][1] - s[0][1]));
        const double sign = area < 0.0 ? -1.0 : 1.0;
        double least = 1e30;
        for (size_t i = 0; i < 3; ++i)
        {
            const std::array<double, 2> &a = s.at(i);
            const std::array<double, 2> &b = s.at((i + 1) % 3);
            const double ex = b[0] - a[0];
            const double ey = b[1] - a[1];
            least = std::min(least, sign * ((ex * (py - a[1])) - (ey * (px - a[0]))) / std::hypot(ex, ey));
        }
        return least;
    }

    // Barycentrics of a point in the triangle's plane.
    D3 barycentrics(const std::array<D3, 3> &t, const D3 &p)
    {
        const D3 n = cross3(sub(t[1], t[0]), sub(t[2], t[0]));
        const double area = dot3(n, n);
        const double b0 = dot3(cross3(sub(t[1], p), sub(t[2], p)), n) / area;
        const double b1 = dot3(cross3(sub(t[2], p), sub(t[0], p)), n) / area;
        return { b0, b1, 1.0 - b0 - b1 };
    }

    // The direct reflection of shared/brdf.slang with the callers' clamps (task 3.2s).
    D3 brdf(const D3 &base_color, double metallic, double roughness, double ior, const D3 &n, const D3 &v, const D3 &l)
    {
        const D3 h = unit(add(l, v));
        std::array<double, render::cpu::SHARED_INPUTS> x{};
        x[0] = base_color[0];
        x[1] = base_color[1];
        x[2] = base_color[2];
        x[3] = metallic;
        x[4] = roughness;
        x[5] = ior;
        x[6] = ref::clamp01(dot3(n, l));
        x[7] = std::clamp(dot3(n, v), 1e-4, 1.0);
        x[8] = ref::clamp01(dot3(n, h));
        x[9] = ref::clamp01(dot3(v, h));
        return ref::brdf_direct(x);
    }

    D3 times(const D3 &a, const D3 &b)
    {
        return { a[0] * b[0], a[1] * b[1], a[2] * b[2] };
    }

    // Triangle-list geometry with normals and one UV set.
    struct Geometry
    {
        std::vector<D3> positions;
        std::vector<D3> normals;
        std::vector<std::array<double, 2>> uvs;
        std::vector<uint32_t> indices;
    };

    prep::PreparedMesh mesh_of(const Geometry &g)
    {
        prep::PreparedPrimitive p;
        for (size_t i = 0; i < g.positions.size(); ++i)
        {
            p.positions.push_back(narrow(g.positions[i]));
            p.normals.push_back(narrow(g.normals[i]));
        }
        if (!g.uvs.empty())
        {
            p.uvs.emplace_back();
            for (const std::array<double, 2> &uv : g.uvs)
            {
                p.uvs[0].emplace_back(static_cast<float>(uv[0]), static_cast<float>(uv[1]));
            }
        }
        p.indices = g.indices;
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, cy), with UVs
    // from uv0 at its bottom left to uv1 at its top right.
    Geometry square(
        double z,
        double half,
        std::array<double, 2> uv0 = { 0.0, 0.0 },
        std::array<double, 2> uv1 = { 1.0, 1.0 },
        double cx = 0.0,
        double cy = 0.0
    )
    {
        Geometry g;
        g.positions = { { cx - half, cy - half, z },
                        { cx + half, cy - half, z },
                        { cx + half, cy + half, z },
                        { cx - half, cy + half, z } };
        g.normals.assign(4, D3{ 0.0, 0.0, 1.0 });
        g.uvs = { { uv0[0], uv0[1] }, { uv1[0], uv0[1] }, { uv1[0], uv1[1] }, { uv0[0], uv1[1] } };
        g.indices = { 0, 1, 2, 0, 2, 3 };
        return g;
    }

    // A UV sphere wound counterclockwise seen from outside, without the degenerate pole triangles.
    Geometry sphere(const D3 &center, double radius, uint32_t stacks = 48, uint32_t slices = 96)
    {
        Geometry g;
        for (uint32_t i = 0; i <= stacks; ++i)
        {
            const double theta = PI * i / stacks;
            for (uint32_t j = 0; j <= slices; ++j)
            {
                const double phi = 2.0 * PI * j / slices;
                const D3 n = { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                g.normals.push_back(n);
                g.positions.push_back(add(center, scale(n, radius)));
                g.uvs.push_back({ static_cast<double>(j) / slices, 1.0 - (static_cast<double>(i) / stacks) });
            }
        }
        const auto vertex = [slices](uint32_t i, uint32_t j) { return (i * (slices + 1)) + j; };
        const auto emit = [&](uint32_t a, uint32_t b, uint32_t c)
        {
            const D3 n = cross3(sub(g.positions[b], g.positions[a]), sub(g.positions[c], g.positions[a]));
            if (dot3(n, n) < 1e-18)
            {
                return;
            }
            if (dot3(n, g.normals[a]) < 0.0)
            {
                std::swap(b, c);
            }
            g.indices.insert(g.indices.end(), { a, b, c });
        };
        for (uint32_t i = 0; i < stacks; ++i)
        {
            for (uint32_t j = 0; j < slices; ++j)
            {
                emit(vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1));
                emit(vertex(i, j), vertex(i + 1, j + 1), vertex(i, j + 1));
            }
        }
        return g;
    }

    prep::Material lit_material(const D3 &base_color, double metallic, double roughness)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(base_color[0]), static_cast<float>(base_color[1]),
                         static_cast<float>(base_color[2]), 1.0f };
        m.metallic = static_cast<float>(metallic);
        m.roughness = static_cast<float>(roughness);
        return m;
    }

    prep::Material emissive_material(const D3 &emissive)
    {
        prep::Material m = lit_material({ 0.0, 0.0, 0.0 }, 0.0, 1.0);
        m.emissive = narrow(emissive);
        return m;
    }

    void put_half(std::vector<uint8_t> &texels, size_t texel, const D3 &c)
    {
        const std::array<uint16_t, 4> half = { prep::float_to_half(static_cast<float>(c[0])),
                                               prep::float_to_half(static_cast<float>(c[1])),
                                               prep::float_to_half(static_cast<float>(c[2])),
                                               prep::float_to_half(1.0f) };
        std::memcpy(texels.data() + (texel * 8), half.data(), sizeof(half));
    }

    // An RGBA16F image of one level, linear, texel (x, y) from `color` with row 0 at the top.
    prep::PreparedImage half_image(uint32_t width, uint32_t height, const std::function<D3(uint32_t, uint32_t)> &color)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA16F;
        image.linear = true;
        image.levels.push_back({ width, height, 0 });
        image.texels.resize(size_t{ width } * height * 8);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                put_half(image.texels, (size_t{ y } * width) + x, color(x, y));
            }
        }
        return image;
    }

    // An equirectangular RGBA32F image of the radiance `sky(direction)` prepared as an environment,
    // with prep's orientation (+Y on the top row, +X at the horizontal center).
    prep::Environment environment_of(const std::function<D3(const D3 &)> &sky, platform::ThreadPool &pool)
    {
        constexpr uint32_t width = 128;
        constexpr uint32_t height = 64;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        image.levels.push_back({ width, height, std::vector<uint8_t>(size_t{ width } * height * 16) });
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const double theta = PI * (y + 0.5) / height;
                const double phi = 2.0 * PI * (((x + 0.5) / width) - 0.5);
                const D3 c = sky({ std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) });
                const std::array<float, 4> texel = { static_cast<float>(c[0]), static_cast<float>(c[1]),
                                                     static_cast<float>(c[2]), 1.0f };
                std::memcpy(image.levels[0].pixels.data() + (((size_t{ y } * width) + x) * 16), texel.data(), 16);
            }
        }
        platform::Expected<prep::Environment, std::string> prepared = prep::prepare_environment(image, &pool, nullptr);
        if (!prepared)
        {
            ASSERT_FAIL(prepared.error());
        }
        return std::move(*prepared);
    }

    // Turns +X toward -Z by `radians` about +Y; column-major.
    mat4 rotation_y(double radians)
    {
        mat4 m = mat4::identity();
        m.m[0][0] = static_cast<float>(std::cos(radians));
        m.m[0][2] = static_cast<float>(-std::sin(radians));
        m.m[2][0] = static_cast<float>(std::sin(radians));
        m.m[2][2] = static_cast<float>(std::cos(radians));
        return m;
    }

    Rows rows_of(const mat4 &m, const D3 &translation = {})
    {
        Rows rows{};
        for (size_t r = 0; r < 3; ++r)
        {
            rows.at(r) = { static_cast<double>(m.m[0][r]), static_cast<double>(m.m[1][r]),
                           static_cast<double>(m.m[2][r]), translation.at(r) };
        }
        return rows;
    }

    D3 apply(const Rows &m, const D3 &p, double w = 1.0)
    {
        return { dot3({ m[0][0], m[0][1], m[0][2] }, p) + (m[0][3] * w),
                 dot3({ m[1][0], m[1][1], m[1][2] }, p) + (m[1][3] * w),
                 dot3({ m[2][0], m[2][1], m[2][2] }, p) + (m[2][3] * w) };
    }

    bool black(const Pixel &p)
    {
        return p[0] == 0 && p[1] == 0 && p[2] == 0;
    }

    // Over a black background: whether a pixel lies within two pixels of a change between black
    // and not, where the same surface drawn through different float paths may cover differently.
    bool near_silhouette(const Pixels &a, uint32_t x, uint32_t y)
    {
        const bool covered = !black(a.at(x, y));
        for (int dy = -2; dy <= 2; ++dy)
        {
            for (int dx = -2; dx <= 2; ++dx)
            {
                const int nx = static_cast<int>(x) + dx;
                const int ny = static_cast<int>(y) + dy;
                if (nx < 0 || ny < 0 || nx >= static_cast<int>(a.width) || ny >= static_cast<int>(a.height))
                {
                    continue;
                }
                if (!black(a.at(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny))) != covered)
                {
                    return true;
                }
            }
        }
        return false;
    }

    // Two images agree within `tolerance` codes wherever `skip` is false; returns how many of the
    // compared pixels are not black in `a`.
    size_t expect_same(
        const Pixels &a,
        const Pixels &b,
        int tolerance,
        const std::function<bool(uint32_t, uint32_t)> &skip,
        std::string_view what
    )
    {
        size_t compared = 0;
        for (uint32_t y = 0; y < a.height; ++y)
        {
            for (uint32_t x = 0; x < a.width; ++x)
            {
                if (skip(x, y))
                {
                    continue;
                }
                compared += black(a.at(x, y)) ? 0U : 1U;
                for (size_t c = 0; c < 4; ++c)
                {
                    if (std::abs(static_cast<int>(a.at(x, y).at(c)) - static_cast<int>(b.at(x, y).at(c))) > tolerance)
                    {
                        ASSERT_FAIL(
                            std::string(what) + ": pixel " + std::to_string(x) + "," + std::to_string(y) +
                            " differs: " + std::to_string(a.at(x, y).at(c)) + " and " + std::to_string(b.at(x, y).at(c))
                        );
                    }
                }
            }
        }
        return compared;
    }

    frame::Light directional(const D3 &direction, const D3 &radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = narrow(direction);
        l.radiance = narrow(radiance);
        return l;
    }

    D3 tonemap(frame::ToneMapper mapper, const D3 &c)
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
        return { ref::clamp01(c[0]), ref::clamp01(c[1]), ref::clamp01(c[2]) };
    }
    // The split-sum table's (scale, bias) as the shader reads it: bilinear at (u, v) with clamped
    // edges, texel centers at (i + 0.5) / size, row 0 at v = 0.
    std::array<double, 2> table_at(const prep::PreparedImage &table, double u, double v)
    {
        const auto width = static_cast<int>(table.levels[0].width);
        const auto height = static_cast<int>(table.levels[0].height);
        const auto channel = [&](int x, int y, size_t c)
        {
            const size_t texel = (static_cast<size_t>(std::clamp(y, 0, height - 1)) * static_cast<size_t>(width)) +
                                 static_cast<size_t>(std::clamp(x, 0, width - 1));
            uint16_t half = 0;
            std::memcpy(&half, table.texels.data() + (texel * 8) + (c * 2), sizeof(half));
            return static_cast<double>(prep::half_to_float(half));
        };
        const double fx = (u * width) - 0.5;
        const double fy = (v * height) - 0.5;
        const int x0 = static_cast<int>(std::floor(fx));
        const int y0 = static_cast<int>(std::floor(fy));
        const double ax = fx - x0;
        const double ay = fy - y0;
        std::array<double, 2> out{};
        for (size_t c = 0; c < 2; ++c)
        {
            out.at(c) = ((1.0 - ay) * (((1.0 - ax) * channel(x0, y0, c)) + (ax * channel(x0 + 1, y0, c)))) +
                        (ay * (((1.0 - ax) * channel(x0, y0 + 1, c)) + (ax * channel(x0 + 1, y0 + 1, c))));
        }
        return out;
    }
} // namespace

// Barycentrics, UVs and normals come from the id alone (PLAN 5.4.1). A gradient texture whose
// bilinear filter maps UV (u, v) in [0.25, 0.75] to the color (2u - 0.5, 2v - 0.5, 0) shows the
// interpolated UVs as emission; a white diffuse surface under a light from the eye shows the
// interpolated normal. The triangle leans away from the eye, so affine interpolation would fail.
TEST(gpu_shading, reconstruction)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 80;
    Geometry tri;
    tri.positions = { { -1.0, -0.8, -3.0 }, { 1.2, -0.6, -4.5 }, { -0.2, 1.0, -2.5 } };
    tri.normals = { unit({ 0.3, 0.1, 1.0 }), unit({ -0.4, 0.2, 1.0 }), unit({ 0.1, -0.5, 1.0 }) };
    tri.uvs = { { 0.3, 0.3 }, { 0.7, 0.35 }, { 0.4, 0.7 } };
    tri.indices = { 0, 1, 2 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(tri));
    prep::Material gradient = emissive_material({ 1.0, 1.0, 1.0 });
    gradient.emissive_texture.texture = 0;
    scene.materials = { gradient, lit_material({ 1.0, 1.0, 1.0 }, 0.0, 1.0) };
    scene.images.push_back(half_image(2, 2, [](uint32_t x, uint32_t y) { return D3{ x * 1.0, 1.0 - y, 0.0 }; }));
    scene.samplers.push_back({ .mip = prep::Filter::Nearest,
                               .wrap_u = prep::Wrap::ClampToEdge,
                               .wrap_v = prep::Wrap::ClampToEdge,
                               .anisotropy = 1.0f });
    scene.textures.push_back({ 0, 0 });
    upload(gpu, scene);

    const D3 toward_eye = { 0.0, 0.0, 1.0 };
    for (uint32_t material = 0; material < 2; ++material)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0);
        f.draws[0].material = material;
        if (material == 1)
        {
            f.lights.push_back(directional(scale(toward_eye, -1.0), { 0.7, 0.7, 0.7 }));
        }
        const Pixels image = pixels_of(gpu.render(f));
        const std::array<D3, 3> corners = { tri.positions[0], tri.positions[1], tri.positions[2] };
        size_t inside = 0;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                // Edge pixels may be covered either way.
                if (inside_by(f.view, corners, x + 0.5, y + 0.5) < 0.5)
                {
                    continue;
                }
                ++inside;
                const Ray ray = ray_at(f.view, x, y);
                const D3 p =
                    hit_plane(ray, corners[0], cross3(sub(corners[1], corners[0]), sub(corners[2], corners[0])));
                const D3 b = barycentrics(corners, p);
                if (material == 0)
                {
                    const double u = (b[0] * tri.uvs[0][0]) + (b[1] * tri.uvs[1][0]) + (b[2] * tri.uvs[2][0]);
                    const double v = (b[0] * tri.uvs[0][1]) + (b[1] * tri.uvs[1][1]) + (b[2] * tri.uvs[2][1]);
                    expect_codes(image, x, y, { (2.0 * u) - 0.5, (2.0 * v) - 0.5, 0.0 }, 2, "uv");
                    continue;
                }
                const D3 n =
                    unit(add(add(scale(tri.normals[0], b[0]), scale(tri.normals[1], b[1])), scale(tri.normals[2], b[2]))
                    );
                const D3 reflected = brdf({ 1.0, 1.0, 1.0 }, 0.0, 1.0, 1.5, n, scale(ray.direction, -1.0), toward_eye);
                expect_codes(image, x, y, scale(reflected, 0.7), 2, "normal");
            }
        }
        ASSERT_TRUE(inside > 500);
    }
}

// A plane lit by one directional light: every pixel against brdf_direct times the radiance, with
// the view vector of its own ray.
TEST(gpu_shading, directional_light)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const D3 base_color = { 0.8, 0.6, 0.4 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    for (const double metallic : { 0.0, 1.0 })
    {
        for (const double roughness : { 0.5, 1.0 })
        {
            scene.materials.push_back(lit_material(base_color, metallic, roughness));
        }
    }
    upload(gpu, scene);
    const D3 travel = unit({ 0.3, -0.4, -1.0 });
    const D3 radiance = { 0.7, 0.7, 0.7 };
    for (uint32_t material = 0; material < 4; ++material)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0);
        f.draws[0].material = material;
        f.lights.push_back(directional(travel, radiance));
        const Pixels image = pixels_of(gpu.render(f));
        const double metallic = material < 2 ? 0.0 : 1.0;
        const double roughness = material % 2 == 0 ? 0.5 : 1.0;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const Ray ray = ray_at(f.view, x, y);
                const D3 reflected = brdf(
                    base_color, metallic, roughness, 1.5, { 0.0, 0.0, 1.0 }, scale(ray.direction, -1.0),
                    scale(travel, -1.0)
                );
                expect_codes(image, x, y, times(reflected, radiance), 2, "directional");
            }
        }
    }
}

// Point lights with a range window, with the decay kinds and with an attenuation triple, and a
// spot whose cone edge crosses the image (PLAN 5.4.4).
TEST(gpu_shading, point_and_spot)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const D3 base_color = { 0.9, 0.9, 0.9 };
    constexpr double roughness = 0.7;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    scene.materials.push_back(lit_material(base_color, 0.0, roughness));
    upload(gpu, scene);

    std::vector<frame::Light> lights;
    frame::Light windowed;
    windowed.type = frame::LightType::Point;
    windowed.position = { 0.3f, 0.2f, -2.0f };
    windowed.radiance = { 2.0f, 1.5f, 1.0f };
    windowed.range = 2.5f;
    windowed.decay = scene::LightDecay::Quadratic;
    lights.push_back(windowed);
    frame::Light linear = windowed;
    linear.range = std::numeric_limits<float>::infinity();
    linear.decay = scene::LightDecay::Linear;
    lights.push_back(linear);
    frame::Light constant = linear;
    constant.decay = scene::LightDecay::None;
    constant.radiance = { 0.6f, 0.6f, 0.6f };
    lights.push_back(constant);
    frame::Light attenuated = linear;
    attenuated.has_attenuation = true;
    attenuated.attenuation = { 1.0f, 0.5f, 0.25f };
    lights.push_back(attenuated);
    frame::Light spot;
    spot.type = frame::LightType::Spot;
    spot.position = { 0.0f, 0.0f, -1.5f };
    spot.direction = { 0.0f, 0.0f, -1.0f };
    spot.radiance = { 3.0f, 3.0f, 3.0f };
    spot.range = std::numeric_limits<float>::infinity();
    spot.inner_cone = 0.25f;
    spot.outer_cone = 0.45f;
    lights.push_back(spot);

    for (const frame::Light &light : lights)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0);
        f.lights.push_back(light);
        const Pixels image = pixels_of(gpu.render(f));
        size_t dark = 0;
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const Ray ray = ray_at(f.view, x, y);
                const D3 p = hit_plane(ray, { 0.0, 0.0, -3.0 }, { 0.0, 0.0, 1.0 });
                const D3 to_light = sub(widen(light.position), p);
                const double distance = std::sqrt(dot3(to_light, to_light));
                const D3 l = scale(to_light, 1.0 / distance);
                double weight = light.has_attenuation ? ref::attenuation_falloff(
                                                            distance, static_cast<double>(light.attenuation.x),
                                                            static_cast<double>(light.attenuation.y),
                                                            static_cast<double>(light.attenuation.z)
                                                        )
                                                      : ref::decay_falloff(distance, static_cast<int>(light.decay));
                weight *=
                    ref::range_window(distance, std::isfinite(light.range) ? static_cast<double>(light.range) : 0.0);
                if (light.type == frame::LightType::Spot)
                {
                    weight *= ref::spot_cone(
                        dot3(scale(l, -1.0), widen(light.direction)), std::cos(static_cast<double>(light.outer_cone)),
                        std::cos(static_cast<double>(light.inner_cone))
                    );
                }
                const D3 reflected =
                    brdf(base_color, 0.0, roughness, 1.5, { 0.0, 0.0, 1.0 }, scale(ray.direction, -1.0), l);
                const D3 expected = scale(times(reflected, widen(light.radiance)), weight);
                expect_codes(image, x, y, expected, 2, "point and spot");
                dark += expected[0] == 0.0 ? 1U : 0U;
            }
        }
        // The window and the cone each leave part of the plane unlit.
        if ((light.type == frame::LightType::Spot || std::isfinite(light.range)) && dark == 0)
        {
            ASSERT_FAIL("the cutoff of the window or the cone is outside the image");
        }
    }
}

// A sphere under a uniform environment of radiance 0.5: the white furnace, which energy
// compensation keeps near the environment for every roughness, metal or white dielectric.
TEST(gpu_shading, environment)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t size = 128;
    constexpr double radiance = 0.5;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, -4.0 }, 1.0)));
    scene.environments.push_back(environment_of([](const D3 &) { return D3{ radiance, radiance, radiance }; }, pool));
    scene.brdf_table = prep::brdf_table(&pool);
    const std::array<std::array<double, 2>, 7> materials = {
        { { 1.0, 0.0 }, { 1.0, 0.25 }, { 1.0, 0.5 }, { 1.0, 0.75 }, { 1.0, 1.0 }, { 0.0, 0.5 }, { 0.0, 1.0 } }
    };
    for (const std::array<double, 2> &m : materials)
    {
        scene.materials.push_back(lit_material({ 1.0, 1.0, 1.0 }, m[0], m[1]));
    }
    upload(gpu, scene);
    for (uint32_t material = 0; material < materials.size(); ++material)
    {
        frame::FrameDesc f = frame_of(size, size);
        add_draw(f, 0);
        f.draws[0].material = material;
        const Pixels image = pixels_of(gpu.render(f));
        const std::array<double, 2> center = to_pixel(f.view, { 0.0, 0.0, -4.0 });
        const std::array<double, 2> rim = to_pixel(f.view, { 1.0, 0.0, -4.0 });
        // Pixels well inside the outline, where N.V stays above about 0.6.
        const double inner = 0.8 * (rim[0] - center[0]);
        size_t checked = 0;
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                if (std::hypot(x + 0.5 - center[0], y + 0.5 - center[1]) > inner)
                {
                    continue;
                }
                ++checked;
                for (size_t c = 0; c < 3; ++c)
                {
                    const double got = decoded(image.at(x, y).at(c));
                    if (std::abs(got - radiance) > 0.03 * radiance)
                    {
                        ASSERT_FAIL(
                            "material " + std::to_string(material) + ": pixel " + std::to_string(x) + "," +
                            std::to_string(y) + " is " + std::to_string(got)
                        );
                    }
                }
            }
        }
        ASSERT_TRUE(checked > 1000);
    }

    // A colored dielectric shows ibl_radiance per pixel, which under a uniform environment is the
    // base color times the radiance plus the specular part the table describes.
    const D3 base_color = { 0.8, 0.5, 0.2 };
    constexpr double roughness = 0.6;
    scene.materials.push_back(lit_material(base_color, 0.0, roughness));
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(size, size);
    add_draw(f, 0);
    f.draws[0].material = static_cast<uint32_t>(materials.size());
    const Pixels image = pixels_of(gpu.render(f));
    const D3 center = { 0.0, 0.0, -4.0 };
    const std::array<double, 2> middle = to_pixel(f.view, center);
    const double inner = 0.8 * (to_pixel(f.view, { 1.0, 0.0, -4.0 })[0] - middle[0]);
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            if (std::hypot(x + 0.5 - middle[0], y + 0.5 - middle[1]) > inner)
            {
                continue;
            }
            const Ray ray = ray_at(f.view, x, y);
            const double along = dot3(ray.direction, center);
            const double t = along - std::sqrt((along * along) - dot3(center, center) + 1.0);
            const D3 n = sub(scale(ray.direction, t), center);
            const double n_dot_v = std::clamp(-dot3(n, ray.direction), 1e-4, 1.0);
            const std::array<double, 2> table = table_at(*scene.brdf_table, n_dot_v, roughness);
            std::array<double, render::cpu::SHARED_INPUTS> sh{};
            for (size_t k = 0; k < 9; ++k)
            {
                const D3 coefficient = widen(scene.environments[0].irradiance.at(k));
                sh.at(k * 3) = coefficient[0];
                sh.at((k * 3) + 1) = coefficient[1];
                sh.at((k * 3) + 2) = coefficient[2];
            }
            sh[27] = n[0];
            sh[28] = n[1];
            sh[29] = n[2];
            const D3 irradiance = ref::sh_irradiance(sh);
            const std::array<double, render::cpu::SHARED_INPUTS> in = { base_color[0], base_color[1], base_color[2],
                                                                        0.0,           roughness,     1.5,
                                                                        n_dot_v,       table[0],      table[1],
                                                                        radiance,      radiance,      radiance,
                                                                        irradiance[0], irradiance[1], irradiance[2] };
            expect_codes(image, x, y, ref::ibl_radiance(in), 2, "colored dielectric");
        }
    }
}

// Turning the environment by R equals turning the scene and the camera by R^-1: lighting,
// reflections and the background agree.
TEST(gpu_shading, environment_rotation)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t size = 96;
    prep::PreparedScene scene;
    const D3 center = { 0.0, 0.0, -4.0 };
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, 0.0 }, 1.0)));
    // Warm from +X, cool from -Z, bright above: no rotation about Y leaves it unchanged.
    scene.environments.push_back(environment_of(
        [](const D3 &d)
        {
            return D3{ 0.3 + (0.25 * std::max(d[0], 0.0)) + (0.4 * std::max(d[1], 0.0)),
                       0.3 + (0.4 * std::max(d[1], 0.0)), 0.3 + (0.5 * std::max(-d[2], 0.0)) };
        },
        pool
    ));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.materials = { lit_material({ 0.9, 0.9, 0.9 }, 1.0, 0.3), lit_material({ 0.8, 0.5, 0.3 }, 0.0, 0.6) };
    upload(gpu, scene);

    const mat4 turn = rotation_y(PI / 2.0);
    const mat4 back = rotation_y(-PI / 2.0);
    for (uint32_t material = 0; material < 2; ++material)
    {
        frame::FrameDesc turned = frame_of(size, size);
        turned.look.background = frame::Background::Environment;
        turned.environment_rotation = turn;
        add_draw(turned, 0, rows_of(mat4::identity(), center));
        turned.draws[0].material = material;

        frame::FrameDesc still = frame_of(size, size);
        still.look.background = frame::Background::Environment;
        still.view.view = turn;
        still.view.inverse_view = back;
        const Rows scene_back = rows_of(back);
        add_draw(still, 0, rows_of(back, apply(scene_back, center)));
        still.draws[0].material = material;

        frame::FrameDesc unturned = turned;
        unturned.environment_rotation = mat4::identity();

        const Pixels a = pixels_of(gpu.render(turned));
        const Pixels b = pixels_of(gpu.render(still));
        const Pixels c = pixels_of(gpu.render(unturned));
        // The outline of the sphere, as seen from the eye at the origin, is a circle on screen
        // about the center's projection; pixels within two of it may be covered either way.
        const std::array<double, 2> middle = to_pixel(turned.view, center);
        const double half_angle = std::asin(1.0 / std::sqrt(dot3(center, center)));
        const double radius = std::tan(half_angle) / std::tan(static_cast<double>(YFOV) / 2.0) * (size / 2.0);
        const auto outline = [&](uint32_t x, uint32_t y)
        { return std::abs(std::hypot(x + 0.5 - middle[0], y + 0.5 - middle[1]) - radius) < 2.0; };
        ASSERT_TRUE(expect_same(a, b, 2, outline, "rotation") > size * size / 2);
        ASSERT_FALSE(a.rgba == c.rgba);
    }
}

// A checker texture whose mip levels each have their own colors, seen where one pixel spans
// four level-0 texels, so only level 2 shows. Pixel centers fall a quarter texel off the texel
// centers, so nearest and linear filters differ, and the UVs run past [0, 1] on both sides, so
// the wrap modes do. An ambient light of 1 makes the radiance the base color.
TEST(gpu_shading, textures)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t size = 32;
    constexpr uint32_t level2 = 16; // texels across level 2
    // Level k is a checker of 2-texel cells in black and colors[k]; level 2 is white.
    const std::array<std::array<uint8_t, 3>, 7> colors = { { { 255, 0, 0 },
                                                             { 0, 255, 0 },
                                                             { 255, 255, 255 },
                                                             { 0, 0, 255 },
                                                             { 255, 0, 255 },
                                                             { 0, 255, 255 },
                                                             { 255, 255, 0 } } };
    prep::PreparedImage checker;
    checker.srgb = true;
    prep::lay_out_levels(checker, 64, 64);
    ASSERT_EQ(checker.levels.size(), colors.size());
    const auto lit = [](uint32_t x, uint32_t y) { return ((x / 2) + (y / 2)) % 2 == 0; };
    for (size_t k = 0; k < checker.levels.size(); ++k)
    {
        const prep::MipLevel &level = checker.levels[k];
        for (uint32_t y = 0; y < level.height; ++y)
        {
            for (uint32_t x = 0; x < level.width; ++x)
            {
                uint8_t *texel = checker.texels.data() + level.offset + (((size_t{ y } * level.width) + x) * 4);
                for (size_t c = 0; c < 3; ++c)
                {
                    texel[c] = lit(x, y) ? colors.at(k).at(c) : 0;
                }
                texel[3] = 255;
            }
        }
    }

    // The view is 2 units tall and wide; UVs run from -0.5 to 1.5 across it, 16 pixels per unit,
    // shifted by a quarter of a level-2 texel.
    constexpr double shift = 0.25 / level2;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-1.0, 1.0, { -0.5 + shift, -0.5 + shift }, { 1.5 + shift, 1.5 + shift })));
    scene.images.push_back(std::move(checker));
    for (const prep::Wrap wrap : { prep::Wrap::Repeat, prep::Wrap::ClampToEdge })
    {
        for (const prep::Filter filter : { prep::Filter::Nearest, prep::Filter::Linear })
        {
            scene.samplers.push_back({ .mag = filter,
                                       .min = filter,
                                       .mip = prep::Filter::Linear,
                                       .wrap_u = wrap,
                                       .wrap_v = wrap,
                                       .anisotropy = 1.0f });
            scene.textures.push_back({ 0, static_cast<uint32_t>(scene.samplers.size() - 1) });
            prep::Material m = lit_material({ 1.0, 1.0, 1.0 }, 0.0, 1.0);
            m.base_color_texture.texture = static_cast<uint32_t>(scene.textures.size() - 1);
            scene.materials.push_back(m);
        }
    }
    upload(gpu, scene);

    for (uint32_t material = 0; material < 4; ++material)
    {
        const bool repeat = material < 2;
        const bool linear = material % 2 == 1;
        frame::FrameDesc f = frame_of(size, size, 1.0f);
        add_draw(f, 0);
        f.draws[0].material = material;
        frame::Light ambient;
        ambient.type = frame::LightType::Ambient;
        f.lights.push_back(ambient);
        const Pixels image = pixels_of(gpu.render(f));
        // Level-2 texel value in linear, after the wrap.
        const auto texel = [&](int tx, int ty)
        {
            const auto wrap = [repeat](int t)
            {
                return repeat ? ((t % static_cast<int>(level2)) + static_cast<int>(level2)) % static_cast<int>(level2)
                              : std::clamp(t, 0, static_cast<int>(level2) - 1);
            };
            return lit(static_cast<uint32_t>(wrap(tx)), static_cast<uint32_t>(wrap(ty))) ? 1.0 : 0.0;
        };
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                // Sampling coordinates in level-2 texels: u to the right, rows from the top.
                const double u = (-0.5 + shift + ((x + 0.5) / level2)) * level2;
                const double v = (1.0 - (1.5 + shift - ((y + 0.5) / level2))) * level2;
                double expected = 0.0;
                if (linear)
                {
                    const double fx = u - 0.5;
                    const double fy = v - 0.5;
                    const int x0 = static_cast<int>(std::floor(fx));
                    const int y0 = static_cast<int>(std::floor(fy));
                    const double ax = fx - x0;
                    const double ay = fy - y0;
                    expected = ((1.0 - ay) * (((1.0 - ax) * texel(x0, y0)) + (ax * texel(x0 + 1, y0)))) +
                               (ay * (((1.0 - ax) * texel(x0, y0 + 1)) + (ax * texel(x0 + 1, y0 + 1))));
                }
                else
                {
                    expected = texel(static_cast<int>(std::floor(u)), static_cast<int>(std::floor(v)));
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    const double got = decoded(image.at(x, y).at(c));
                    if (std::abs(got - expected) > 0.012)
                    {
                        ASSERT_FAIL(
                            "material " + std::to_string(material) + ": pixel " + std::to_string(x) + "," +
                            std::to_string(y) + " is " + std::to_string(got) + ", want " + std::to_string(expected)
                        );
                    }
                }
            }
        }
    }
}

// An ellipsoid from a non-uniformly scaled instance, and a mirrored one with flip_winding, shade
// as the same geometry transformed beforehand: positions by the matrix, normals by its inverse
// transpose, and the mirrored copy's winding reversed.
TEST(gpu_shading, normal_matrix)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t size = 96;
    const Geometry ball = sphere({ 0.0, 0.0, 0.0 }, 1.0, 24, 48);
    const std::array<Rows, 2> transforms = {
        Rows{ { { 1.5, 0.2, 0.0, 0.3 }, { 0.0, 0.7, 0.1, -0.2 }, { 0.1, 0.0, 1.0, -5.0 } } },
        Rows{ { { -1.2, 0.0, 0.2, -0.2 }, { 0.1, 0.8, 0.0, 0.1 }, { 0.0, 0.0, 1.1, -5.0 } } },
    };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(ball));
    for (const Rows &m : transforms)
    {
        // Inverse transpose up to a positive scale: the cofactor matrix times the determinant's sign.
        const D3 r0 = { m[0][0], m[0][1], m[0][2] };
        const D3 r1 = { m[1][0], m[1][1], m[1][2] };
        const D3 r2 = { m[2][0], m[2][1], m[2][2] };
        const double sign = dot3(r0, cross3(r1, r2)) < 0.0 ? -1.0 : 1.0;
        const Rows normal_rows = { { { cross3(r1, r2)[0], cross3(r1, r2)[1], cross3(r1, r2)[2], 0.0 },
                                     { cross3(r2, r0)[0], cross3(r2, r0)[1], cross3(r2, r0)[2], 0.0 },
                                     { cross3(r0, r1)[0], cross3(r0, r1)[1], cross3(r0, r1)[2], 0.0 } } };
        Geometry placed = ball;
        for (size_t i = 0; i < ball.positions.size(); ++i)
        {
            placed.positions[i] = apply(m, ball.positions[i]);
            placed.normals[i] = scale(unit(apply(normal_rows, ball.normals[i], 0.0)), sign);
        }
        if (sign < 0.0)
        {
            for (size_t i = 0; i < placed.indices.size(); i += 3)
            {
                std::swap(placed.indices[i + 1], placed.indices[i + 2]);
            }
        }
        scene.meshes.push_back(mesh_of(placed));
    }
    scene.materials.push_back(lit_material({ 0.7, 0.6, 0.5 }, 0.3, 0.4));
    upload(gpu, scene);

    frame::Light point;
    point.type = frame::LightType::Point;
    point.position = { 1.0f, 2.0f, -2.0f };
    point.radiance = { 8.0f, 8.0f, 8.0f };
    point.range = std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < transforms.size(); ++t)
    {
        const bool mirrored = t == 1;
        frame::FrameDesc instanced = frame_of(size, size);
        add_draw(instanced, 0, transforms.at(t), mirrored);
        instanced.lights = { directional(unit({ -0.5, -0.6, -0.4 }), { 0.6, 0.6, 0.6 }), point };
        frame::FrameDesc baked = frame_of(size, size);
        add_draw(baked, static_cast<uint32_t>(t + 1));
        baked.lights = instanced.lights;
        const Pixels a = pixels_of(gpu.render(instanced));
        const Pixels b = pixels_of(gpu.render(baked));
        const auto edges = [&](uint32_t x, uint32_t y) { return near_silhouette(a, x, y) || near_silhouette(b, x, y); };
        ASSERT_TRUE(expect_same(a, b, 2, edges, mirrored ? "mirrored" : "scaled") > 400);
    }
}

// Tone mapping, exposure and the composite over each background (PLAN 5.9): an emissive square
// on the left half, nothing on the right half, against host values.
TEST(gpu_shading, post)
{
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 24;
    // Values a half float holds exactly, so the radiance target adds no rounding.
    const D3 emitted = { 0.75, 0.375, 0.0625 };
    const D3 sky = { 0.25, 0.5, 1.0 };
    constexpr double look_intensity = 1.5;
    constexpr double own_intensity = 2.0;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-2.0, 2.0, { 0.0, 0.0 }, { 1.0, 1.0 }, -2.0, 0.0)));
    scene.materials.push_back(emissive_material(emitted));
    // An environment with a background and no light, so the square keeps its emission.
    prep::Environment env;
    env.intensity = static_cast<float>(own_intensity);
    env.background = half_image(8, 4, [&](uint32_t, uint32_t) { return sky; });
    scene.environments.push_back(std::move(env));
    upload(gpu, scene);

    const vec3 top = { 0.2f, 0.4f, 0.8f };
    const vec3 bottom = { 0.9f, 0.55f, 0.05f };
    for (const frame::ToneMapper mapper : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::Agx,
                                            frame::ToneMapper::Aces, frame::ToneMapper::None })
    {
        for (const float exposure : { -2.0f, 2.0f })
        {
            for (int mode = 0; mode < 4; ++mode)
            {
                frame::FrameDesc f = frame_of(width, height);
                add_draw(f, 0);
                f.look.tone_mapper = mapper;
                f.look.exposure = exposure;
                f.look.environment_intensity = static_cast<float>(look_intensity);
                f.look.background_colors = { top, bottom };
                f.look.background = mode == 0   ? frame::Background::Color
                                    : mode == 1 ? frame::Background::Gradient
                                                : frame::Background::Environment;
                f.look.transparent_background = mode == 3;
                const Pixels image = pixels_of(gpu.render(f));
                const double exposed = std::exp2(static_cast<double>(exposure));
                const D3 shown = tonemap(mapper, scale(emitted, exposed));
                const std::string what = "tone mapper " + std::to_string(static_cast<int>(mapper)) + ", exposure " +
                                         std::to_string(exposure) + ", background " + std::to_string(mode);
                // Over a transparent background an empty pixel shows the tone-mapped zero radiance
                // with coverage max(P), straight: nothing unless a mapper lifts black.
                const D3 lifted = tonemap(mapper, { 0.0, 0.0, 0.0 });
                const double coverage = std::max({ lifted[0], lifted[1], lifted[2], 0.0 });
                for (uint32_t y = 0; y < height; y += 5)
                {
                    expect_codes(image, width / 4, y, shown, 1, what + ", covered");
                    ASSERT_EQ(static_cast<int>(image.at(width / 4, y)[3]), 255);
                    const uint32_t empty = (3 * width) / 4;
                    if (mode == 3)
                    {
                        const int alpha = static_cast<int>(std::floor((coverage * 255.0) + 0.5));
                        ASSERT_NEAR(static_cast<int>(image.at(empty, y)[3]), alpha, 1);
                        if (coverage >= 1.0 / 255.0)
                        {
                            expect_codes(image, empty, y, scale(lifted, 1.0 / coverage), 1, what + ", transparent");
                        }
                        else
                        {
                            ASSERT_TRUE(black(image.at(empty, y)));
                        }
                        continue;
                    }
                    D3 background{};
                    if (mode == 2)
                    {
                        background = tonemap(mapper, scale(sky, exposed * look_intensity * own_intensity));
                    }
                    else
                    {
                        const double t = mode == 0 ? 0.0 : (y + 0.5) / height;
                        for (size_t c = 0; c < 3; ++c)
                        {
                            const double a = widen(top).at(c);
                            background.at(c) = ref::srgb_decode(a + ((widen(bottom).at(c) - a) * t));
                        }
                    }
                    expect_codes(image, empty, y, background, 1, what + ", empty");
                    ASSERT_EQ(static_cast<int>(image.at(empty, y)[3]), 255);
                }
            }
        }
    }
}

// The same frame twice gives the same bytes, also after a larger frame grew the targets.
TEST(gpu_shading, determinism)
{
    platform::ThreadPool pool(8);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, -4.0 }, 1.0)));
    scene.meshes.push_back(mesh_of(square(-6.0, 4.0, { -1.0, -1.0 }, { 2.0, 2.0 })));
    scene.environments.push_back(environment_of(
        [](const D3 &d) { return D3{ 0.4 + (0.3 * d[0]), 0.4 + (0.3 * d[1]), 0.4 + (0.3 * d[2]) }; }, pool
    ));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.images.push_back(half_image(4, 4, [](uint32_t x, uint32_t y) { return D3{ x / 3.0, y / 3.0, 0.5 }; }));
    scene.samplers.push_back({});
    scene.textures.push_back({ 0, 0 });
    prep::Material textured = lit_material({ 1.0, 1.0, 1.0 }, 0.2, 0.5);
    textured.base_color_texture.texture = 0;
    scene.materials = { lit_material({ 0.9, 0.7, 0.5 }, 0.8, 0.3), textured };

    const auto frame_at = [](uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height);
        f.look.background = frame::Background::Environment;
        f.look.tone_mapper = frame::ToneMapper::Agx;
        add_draw(f, 0);
        add_draw(f, 1);
        f.draws[1].material = 1;
        f.lights = { directional(unit({ 0.2, -1.0, -0.3 }), { 1.0, 0.9, 0.8 }) };
        return f;
    };
    const std::unique_ptr<render::Backend> owned = gpu_backend();
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    const frame::FrameDesc small = frame_at(61, 45);
    const Pixels first = pixels_of(gpu.render(small));
    const Pixels again = pixels_of(gpu.render(small));
    ASSERT_TRUE(first.rgba == again.rgba);
    static_cast<void>(gpu.render(frame_at(203, 151)));
    const Pixels after = pixels_of(gpu.render(small));
    ASSERT_TRUE(first.rgba == after.rgba);
}
