#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/background_cases.h"
#include "tests/render/environments.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/render/transmission_materials.h"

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

namespace
{
    using render_test::upload;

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

    // The direct reflection of shared/brdf.slang with the callers' clamps.
    D3 brdf(const D3 &base_color, double metallic, double roughness, double ior, const D3 &n, const D3 &v, const D3 &l)
    {
        const D3 h = unit(add(l, v));
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        x[0] = base_color[0];
        x[1] = base_color[1];
        x[2] = base_color[2];
        x[3] = metallic;
        x[4] = roughness;
        x[5] = x[6] = x[7] = ref::f0_from_ior(ior);
        x[8] = 1.0;
        x[9] = ref::clamp01(dot3(n, l));
        x[10] = std::clamp(dot3(n, v), 1e-4, 1.0);
        x[11] = ref::clamp01(dot3(n, h));
        x[12] = ref::clamp01(dot3(v, h));
        x[13] = 1.0;
        return ref::brdf_direct(x);
    }

    D3 times(const D3 &a, const D3 &b)
    {
        return { a[0] * b[0], a[1] * b[1], a[2] * b[2] };
    }

    // Triangle-list geometry with normals, one UV set and optional tangents.
    struct Geometry
    {
        std::vector<D3> positions;
        std::vector<D3> normals;
        std::vector<std::array<double, 2>> uvs;
        std::vector<std::array<double, 4>> tangents; // w is the handedness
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
        for (const std::array<double, 4> &t : g.tangents)
        {
            p.tangents.emplace_back(
                static_cast<float>(t[0]), static_cast<float>(t[1]), static_cast<float>(t[2]), static_cast<float>(t[3])
            );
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
    // The same tangent at every vertex.
    Geometry with_tangents(Geometry g, const D3 &t, double w)
    {
        g.tangents.assign(g.positions.size(), { t[0], t[1], t[2], w });
        return g;
    }

    using Texel8 = std::array<uint8_t, 4>;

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

    constexpr prep::Sampler NEAREST_CLAMP = { .mag = prep::Filter::Nearest,
                                              .min = prep::Filter::Nearest,
                                              .mip = prep::Filter::Nearest,
                                              .wrap_u = prep::Wrap::ClampToEdge,
                                              .wrap_v = prep::Wrap::ClampToEdge,
                                              .anisotropy = 1.0f };

    // A unorm8 code's linear value, raw or through the sRGB decode.
    D3 unorm(const Texel8 &code)
    {
        return { code[0] / 255.0, code[1] / 255.0, code[2] / 255.0 };
    }
    D3 srgb_unorm(const Texel8 &code)
    {
        return { decoded(code[0]), decoded(code[1]), decoded(code[2]) };
    }

    // normal_mapped of shared/material.slang.
    D3 mapped_normal(const D3 &n, const D3 &t, double w, const D3 &texel, double scale)
    {
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        std::ranges::copy(n, x.begin());
        std::ranges::copy(t, x.begin() + 3);
        x[6] = w;
        std::ranges::copy(texel, x.begin() + 7);
        x[10] = scale;
        return ref::normal_mapped(x);
    }

    // The direct reflection of brdf_direct_specular with the callers' clamps.
    D3 brdf_specular(const D3 &diffuse, const D3 &f0, double roughness, const D3 &n, const D3 &v, const D3 &l)
    {
        const D3 h = unit(add(l, v));
        std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
        std::ranges::copy(diffuse, x.begin());
        std::ranges::copy(f0, x.begin() + 3);
        x[6] = roughness;
        x[7] = ref::clamp01(dot3(n, l));
        x[8] = std::clamp(dot3(n, v), 1e-4, 1.0);
        x[9] = ref::clamp01(dot3(n, h));
        x[10] = ref::clamp01(dot3(v, h));
        return ref::brdf_direct_specular(x);
    }

    // The environment's irradiance at normal `n`, from its SH and its intensity.
    D3 irradiance_at(const prep::Environment &environment, const D3 &n)
    {
        std::array<double, render::cpu::checks::SHARED_INPUTS> sh{};
        for (size_t k = 0; k < 9; ++k)
        {
            const D3 coefficient = widen(environment.irradiance.at(k));
            std::ranges::copy(coefficient, sh.begin() + static_cast<ptrdiff_t>(k * 3));
        }
        std::ranges::copy(n, sh.begin() + 27);
        return scale(ref::sh_irradiance(sh), static_cast<double>(environment.intensity));
    }

    // A material's layer block as the layer table stores it.
    template <class Params> void append_block(std::vector<uint32_t> &table, const Params &params)
    {
        const size_t at = table.size();
        table.resize(at + prep::block_words<Params>());
        std::memcpy(table.data() + at, &params, sizeof(Params));
    }
} // namespace

// Barycentrics, UVs and normals come from the id alone. A gradient texture whose bilinear filter
// maps UV (u, v) in [0.25, 0.75] to the color (2u - 0.5, 2v - 0.5, 0) shows the interpolated UVs as
// emission; a white diffuse surface under a light from the eye shows the interpolated normal. The
// triangle leans away from the eye, so affine interpolation would fail.
TEST(gpu_shading, reconstruction)
{
    const gpu_test::GpuBackend owned;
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
    const gpu_test::GpuBackend owned;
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

// Colors below 0 and NaN leave black, opaque and blended, as on the CPU.
TEST(gpu_shading, colors_no_display_shows_are_black)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    scene.materials.push_back(lit_material({ 0.8, 0.6, 0.4 }, 0.0, 1.0));
    scene.materials.push_back(lit_material({ 0.8, 0.6, 0.4 }, 0.0, 1.0));
    scene.materials.back().emissive = { std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f };
    for (size_t i = 0; i < 2; ++i)
    {
        scene.materials.push_back(scene.materials[i]);
        scene.materials.back().alpha_class = prep::AlphaClass::Blend;
    }
    upload(gpu, scene);
    for (uint32_t material = 0; material < 4; ++material)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, 0);
        f.draws[0].material = material;
        f.draws[0].draw_class = material < 2 ? frame::DrawClass::Opaque : frame::DrawClass::Blend;
        f.lights.push_back(directional({ 0.0, 0.0, -1.0 }, { -5.0, -5.0, -5.0 }));
        const Pixels image = pixels_of(gpu.render(f));
        expect_codes(image, 16, 16, { 0.0, 0.0, 0.0 }, 0, "material " + std::to_string(material));
    }
}

// Point lights with a range window, with the decay kinds and with an attenuation triple, and a spot
// whose cone edge crosses the image.
TEST(gpu_shading, point_and_spot)
{
    const gpu_test::GpuBackend owned;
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
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t size = 128;
    constexpr double radiance = 0.5;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, -4.0 }, 1.0)));
    scene.environments.push_back(render_test::uniform_environment(static_cast<float>(radiance), pool));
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
            const std::array<double, 2> table = render_test::table_at(*scene.brdf_table, n_dot_v, roughness);
            const D3 irradiance = irradiance_at(scene.environments[0], n);
            const std::array<double, render::cpu::checks::SHARED_INPUTS> in = {
                base_color[0], base_color[1], base_color[2], 0.0,           roughness, 0.04,     0.04,
                0.04,          1.0,           n_dot_v,       table[0],      table[1],  radiance, radiance,
                radiance,      irradiance[0], irradiance[1], irradiance[2], 1.0
            };
            expect_codes(image, x, y, ref::ibl_radiance(in), 2, "colored dielectric");
        }
    }
}

// Turning the environment by R equals turning the scene and the camera by R^-1: lighting,
// reflections and the background agree.
TEST(gpu_shading, environment_rotation)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t size = 96;
    prep::PreparedScene scene;
    const D3 center = { 0.0, 0.0, -4.0 };
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, 0.0 }, 1.0)));
    // Warm from +X, cool from -Z, bright above: no rotation about Y leaves it unchanged.
    scene.environments.push_back(render_test::environment_of(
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
    const gpu_test::GpuBackend owned;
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
    const gpu_test::GpuBackend owned;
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

// Tone mapping, exposure and the composite over each background: an emissive square on the left
// half, nothing on the right half, against host values.
TEST(gpu_shading, post)
{
    const gpu_test::GpuBackend owned;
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
    env.background = render_test::panorama_of(8, 4, [](uint32_t, uint32_t) { return vec3{ 0.25f, 0.5f, 1.0f }; });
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

// Texture units may weigh texels in steps of 1/256, which is up to a code per axis and level here.
TEST(gpu_shading, background_footprints)
{
    const gpu_test::GpuBackend owned;
    background_cases::footprints(*owned, 3);
}

TEST(gpu_shading, background_orthographic)
{
    const gpu_test::GpuBackend owned;
    background_cases::orthographic(*owned, 3);
}

// The same frame twice gives the same bytes, also after a larger frame grew the targets.
TEST(gpu_shading, determinism)
{
    platform::ThreadPool pool(8);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere({ 0.0, 0.0, -4.0 }, 1.0)));
    scene.meshes.push_back(mesh_of(square(-6.0, 4.0, { -1.0, -1.0 }, { 2.0, 2.0 })));
    scene.environments.push_back(render_test::environment_of(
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
    const gpu_test::GpuBackend owned;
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

// A plane whose normal map holds one tilted normal, under one directional light: every pixel
// against the BRDF at normal_mapped's normal, for two normal scales and both handedness signs.
TEST(gpu_shading, normal_map)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const D3 base_color = { 0.8, 0.6, 0.4 };
    // Tilted toward +X and -Y, so the bitangent's sign shows.
    const Texel8 code = { 179, 89, 238, 255 };
    prep::PreparedScene scene;
    for (const double w : { 1.0, -1.0 })
    {
        scene.meshes.push_back(mesh_of(with_tangents(square(-3.0, 10.0), { 1.0, 0.0, 0.0 }, w)));
    }
    scene.images.push_back(constant_image(code, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures.push_back({ 0, 0 });
    for (const double normal_scale : { 1.0, 0.5 })
    {
        prep::Material m = lit_material(base_color, 0.0, 0.5);
        m.normal_texture.texture = 0;
        m.normal_texture.scale = static_cast<float>(normal_scale);
        scene.materials.push_back(m);
    }
    upload(gpu, scene);

    struct Case
    {
        uint32_t mesh;
        uint32_t material;
        double w;
        double normal_scale;
    };
    const std::array<Case, 3> cases = { { { 0, 0, 1.0, 1.0 }, { 0, 1, 1.0, 0.5 }, { 1, 0, -1.0, 1.0 } } };
    const D3 travel = unit({ 0.3, -0.4, -1.0 });
    const D3 radiance = { 0.9, 0.9, 0.9 };
    for (const Case &c : cases)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, c.mesh);
        f.draws[0].material = c.material;
        f.lights.push_back(directional(travel, radiance));
        const Pixels image = pixels_of(gpu.render(f));
        const D3 n = mapped_normal({ 0.0, 0.0, 1.0 }, { 1.0, 0.0, 0.0 }, c.w, unorm(code), c.normal_scale);
        const std::string what = "w " + std::to_string(c.w) + ", scale " + std::to_string(c.normal_scale);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const Ray ray = ray_at(f.view, x, y);
                const D3 reflected =
                    brdf(base_color, 0.0, 0.5, 1.5, n, scale(ray.direction, -1.0), scale(travel, -1.0));
                expect_codes(image, x, y, times(reflected, radiance), 2, what);
            }
        }
    }
}

// A double-sided normal-mapped plane seen from behind shades with the negated normal of its front,
// as if its tangent, bitangent and normal all flipped.
TEST(gpu_shading, normal_map_back_face)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const D3 base_color = { 0.7, 0.7, 0.7 };
    const Texel8 code = { 179, 89, 238, 255 };
    // The front faces away from the eye.
    Geometry away = with_tangents(square(-3.0, 10.0), { 1.0, 0.0, 0.0 }, 1.0);
    away.normals.assign(away.positions.size(), D3{ 0.0, 0.0, -1.0 });
    for (size_t i = 0; i < away.indices.size(); i += 3)
    {
        std::swap(away.indices[i + 1], away.indices[i + 2]);
    }
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(away));
    scene.images.push_back(constant_image(code, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures.push_back({ 0, 0 });
    prep::Material m = lit_material(base_color, 0.0, 0.6);
    m.normal_texture.texture = 0;
    scene.materials.push_back(m);
    upload(gpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, 0);
    f.draws[0].cull_back = false;
    const D3 travel = unit({ 0.3, -0.4, -1.0 });
    const D3 radiance = { 0.9, 0.9, 0.9 };
    f.lights.push_back(directional(travel, radiance));
    const Pixels image = pixels_of(gpu.render(f));
    const D3 front = mapped_normal({ 0.0, 0.0, -1.0 }, { 1.0, 0.0, 0.0 }, 1.0, unorm(code), 1.0);
    const D3 n = scale(front, -1.0);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const Ray ray = ray_at(f.view, x, y);
            const D3 reflected = brdf(base_color, 0.0, 0.6, 1.5, n, scale(ray.direction, -1.0), scale(travel, -1.0));
            expect_codes(image, x, y, times(reflected, radiance), 2, "back face");
        }
    }
}

// A normal-mapped quad through a non-uniformly scaled instance, and through a mirrored one with
// flip_winding, shades as the same quad transformed beforehand: positions by the matrix, normals
// by its inverse transpose, tangents by the matrix with w times the determinant's sign, and the
// mirrored copy's winding reversed. The copy with the other sign differs, so the comparison sees
// the handedness.
TEST(gpu_shading, normal_map_mirrored_instance)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t size = 96;
    const Texel8 code = { 200, 70, 220, 255 };
    const std::array<Rows, 2> transforms = {
        Rows{ { { 1.5, 0.2, 0.0, 0.3 }, { 0.0, 0.7, 0.1, -0.2 }, { 0.1, 0.0, 1.0, -5.0 } } },
        Rows{ { { -1.2, 0.0, 0.2, -0.2 }, { 0.1, 0.8, 0.0, 0.1 }, { 0.0, 0.15, 1.1, -5.0 } } },
    };
    const std::array<double, 2> signs = { 1.0, -1.0 };
    prep::PreparedScene scene;
    for (const double w : signs)
    {
        scene.meshes.push_back(mesh_of(with_tangents(square(0.0, 1.0), { 1.0, 0.0, 0.0 }, w)));
    }
    // Mesh 2 + 4 t + 2 k + j: transform t, source sign k, baked with sign j's flip of w.
    for (const Rows &m : transforms)
    {
        const D3 r0 = { m[0][0], m[0][1], m[0][2] };
        const D3 r1 = { m[1][0], m[1][1], m[1][2] };
        const D3 r2 = { m[2][0], m[2][1], m[2][2] };
        const double sign = dot3(r0, cross3(r1, r2)) < 0.0 ? -1.0 : 1.0;
        const Rows normal_rows = { { { cross3(r1, r2)[0], cross3(r1, r2)[1], cross3(r1, r2)[2], 0.0 },
                                     { cross3(r2, r0)[0], cross3(r2, r0)[1], cross3(r2, r0)[2], 0.0 },
                                     { cross3(r0, r1)[0], cross3(r0, r1)[1], cross3(r0, r1)[2], 0.0 } } };
        for (const double w : signs)
        {
            for (const double wrong : { 1.0, -1.0 })
            {
                const Geometry local = with_tangents(square(0.0, 1.0), { 1.0, 0.0, 0.0 }, w);
                Geometry placed = local;
                const D3 x_axis = { 1.0, 0.0, 0.0 };
                const D3 t = unit(apply(m, x_axis, 0.0));
                for (size_t i = 0; i < placed.positions.size(); ++i)
                {
                    placed.positions[i] = apply(m, local.positions[i]);
                    placed.normals[i] = scale(unit(apply(normal_rows, local.normals[i], 0.0)), sign);
                    placed.tangents[i] = { t[0], t[1], t[2], w * sign * wrong };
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
        }
    }
    scene.images.push_back(constant_image(code, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures.push_back({ 0, 0 });
    prep::Material material = lit_material({ 0.7, 0.6, 0.5 }, 0.3, 0.4);
    material.normal_texture.texture = 0;
    scene.materials.push_back(material);
    upload(gpu, scene);

    frame::Light point;
    point.type = frame::LightType::Point;
    point.position = { 1.0f, 2.0f, -2.0f };
    point.radiance = { 8.0f, 8.0f, 8.0f };
    point.range = std::numeric_limits<float>::infinity();
    const std::vector<frame::Light> lights = { directional(unit({ -0.5, -0.6, -0.4 }), { 0.6, 0.6, 0.6 }), point };
    for (uint32_t t = 0; t < transforms.size(); ++t)
    {
        const bool mirrored = t == 1;
        for (uint32_t k = 0; k < signs.size(); ++k)
        {
            frame::FrameDesc instanced = frame_of(size, size);
            add_draw(instanced, k, transforms.at(t), mirrored);
            instanced.lights = lights;
            frame::FrameDesc baked = frame_of(size, size);
            add_draw(baked, 2 + (4 * t) + (2 * k));
            baked.lights = lights;
            frame::FrameDesc flipped = baked;
            flipped.draws[0].mesh += 1;
            const Pixels a = pixels_of(gpu.render(instanced));
            const Pixels b = pixels_of(gpu.render(baked));
            const Pixels c = pixels_of(gpu.render(flipped));
            const auto edges = [&](uint32_t x, uint32_t y)
            { return near_silhouette(a, x, y) || near_silhouette(b, x, y); };
            const std::string what =
                std::string(mirrored ? "mirrored" : "scaled") + ", w " + std::to_string(signs.at(k));
            ASSERT_TRUE(expect_same(a, b, 2, edges, what) > 400);
            ASSERT_FALSE(b.rgba == c.rgba);
        }
    }
}

// Occlusion 0.25 at strength 1 and 0.5 weighs image light and ambient light by
// 1 + strength (occlusion - 1), and leaves a directional light alone.
TEST(gpu_shading, occlusion)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t width = 48;
    constexpr uint32_t height = 32;
    constexpr double radiance = 0.5;
    const D3 base_color = { 0.8, 0.5, 0.2 };
    constexpr double roughness = 0.6;
    const Texel8 code = { 64, 255, 255, 255 };
    const double occlusion = code[0] / 255.0;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    scene.environments.push_back(render_test::uniform_environment(static_cast<float>(radiance), pool));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.images.push_back(constant_image(code, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures.push_back({ 0, 0 });
    const std::array<double, 2> strengths = { 1.0, 0.5 };
    for (const double strength : strengths)
    {
        prep::Material m = lit_material(base_color, 0.0, roughness);
        m.occlusion_texture.texture = 0;
        m.occlusion_texture.scale = static_cast<float>(strength);
        scene.materials.push_back(m);
    }
    upload(gpu, scene);

    const D3 ambient_radiance = { 0.6, 0.6, 0.6 };
    const D3 travel = unit({ 0.3, -0.4, -1.0 });
    const D3 n = { 0.0, 0.0, 1.0 };
    for (uint32_t material = 0; material < strengths.size(); ++material)
    {
        const double weight = 1.0 + (strengths.at(material) * (occlusion - 1.0));
        for (int light = 0; light < 3; ++light)
        {
            frame::FrameDesc f = frame_of(width, height);
            add_draw(f, 0);
            f.draws[0].material = material;
            f.look.environment_intensity = light == 0 ? 1.0f : 0.0f;
            if (light == 1)
            {
                frame::Light ambient;
                ambient.type = frame::LightType::Ambient;
                ambient.radiance = narrow(ambient_radiance);
                f.lights.push_back(ambient);
            }
            if (light == 2)
            {
                f.lights.push_back(directional(travel, { 0.9, 0.9, 0.9 }));
            }
            const Pixels image = pixels_of(gpu.render(f));
            const std::string what =
                "strength " + std::to_string(strengths.at(material)) + ", light " + std::to_string(light);
            for (uint32_t y = 0; y < height; ++y)
            {
                for (uint32_t x = 0; x < width; ++x)
                {
                    const Ray ray = ray_at(f.view, x, y);
                    const D3 v = scale(ray.direction, -1.0);
                    D3 expected{};
                    if (light == 0)
                    {
                        const double n_dot_v = std::clamp(dot3(n, v), 1e-4, 1.0);
                        const std::array<double, 2> table =
                            render_test::table_at(*scene.brdf_table, n_dot_v, roughness);
                        const D3 irradiance = irradiance_at(scene.environments[0], n);
                        const std::array<double, render::cpu::checks::SHARED_INPUTS> in = {
                            base_color[0], base_color[1], base_color[2], 0.0,           roughness, 0.04,     0.04,
                            0.04,          1.0,           n_dot_v,       table[0],      table[1],  radiance, radiance,
                            radiance,      irradiance[0], irradiance[1], irradiance[2], 1.0
                        };
                        expected = scale(ref::ibl_radiance(in), weight);
                    }
                    else if (light == 1)
                    {
                        expected = scale(times(base_color, ambient_radiance), weight);
                    }
                    else
                    {
                        expected = scale(brdf(base_color, 0.0, roughness, 1.5, n, v, scale(travel, -1.0)), 0.9);
                    }
                    expect_codes(image, x, y, expected, 2, what);
                }
            }
        }
    }
}

// Specular-glossiness against brdf_direct_specular, ibl_radiance_specular and the ambient term
// c_diff: F0 is the specular factor times the texture's RGB, and the glossiness its A (one sample
// for both slots) or another texture's channel.
TEST(gpu_shading, specular_glossiness)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t width = 48;
    constexpr uint32_t height = 32;
    constexpr double radiance = 0.5;
    const D3 diffuse = { 0.5, 0.6, 0.7 };
    const D3 specular = { 0.9, 0.8, 0.7 };
    constexpr double glossiness_factor = 0.8;
    const Texel8 specular_code = { 200, 180, 150, 153 };
    const Texel8 glossiness_code = { 0, 102, 0, 255 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    scene.environments.push_back(render_test::uniform_environment(static_cast<float>(radiance), pool));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.images.push_back(constant_image(specular_code, true, true));
    scene.images.push_back(constant_image(glossiness_code, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 }, { 1, 0 } };
    for (uint32_t glossiness_texture = 0; glossiness_texture < 2; ++glossiness_texture)
    {
        prep::Material m = lit_material(diffuse, 0.0, 1.0 - glossiness_factor);
        m.specular_glossiness = true;
        m.specular = narrow(specular);
        m.specular_texture.texture = 0;
        m.glossiness_texture.texture = glossiness_texture;
        m.glossiness_texture.channel =
            static_cast<uint32_t>(glossiness_texture == 0 ? prep::Channel::A : prep::Channel::G);
        scene.materials.push_back(m);
    }
    upload(gpu, scene);

    const D3 f0 = times(specular, srgb_unorm(specular_code));
    const D3 c_diff = scale(diffuse, 1.0 - std::max({ f0[0], f0[1], f0[2] }));
    const D3 travel = unit({ 0.3, -0.4, -1.0 });
    const D3 n = { 0.0, 0.0, 1.0 };
    const D3 ambient_radiance = { 0.6, 0.6, 0.6 };
    for (uint32_t material = 0; material < 2; ++material)
    {
        const double glossiness = material == 0 ? specular_code[3] / 255.0 : glossiness_code[1] / 255.0;
        const double roughness = 1.0 - (glossiness_factor * glossiness);
        for (int light = 0; light < 3; ++light)
        {
            frame::FrameDesc f = frame_of(width, height);
            add_draw(f, 0);
            f.draws[0].material = material;
            f.look.environment_intensity = light == 0 ? 1.0f : 0.0f;
            if (light == 1)
            {
                frame::Light ambient;
                ambient.type = frame::LightType::Ambient;
                ambient.radiance = narrow(ambient_radiance);
                f.lights.push_back(ambient);
            }
            if (light == 2)
            {
                f.lights.push_back(directional(travel, { 0.9, 0.9, 0.9 }));
            }
            const Pixels image = pixels_of(gpu.render(f));
            const std::string what = "material " + std::to_string(material) + ", light " + std::to_string(light);
            for (uint32_t y = 0; y < height; ++y)
            {
                for (uint32_t x = 0; x < width; ++x)
                {
                    const Ray ray = ray_at(f.view, x, y);
                    const D3 v = scale(ray.direction, -1.0);
                    D3 expected{};
                    if (light == 0)
                    {
                        const double clamped = std::max(roughness, 0.03);
                        const double n_dot_v = std::clamp(dot3(n, v), 1e-4, 1.0);
                        const std::array<double, 2> table = render_test::table_at(*scene.brdf_table, n_dot_v, clamped);
                        const D3 irradiance = irradiance_at(scene.environments[0], n);
                        const std::array<double, render::cpu::checks::SHARED_INPUTS> in = {
                            diffuse[0], diffuse[1],    diffuse[2],    f0[0],        f0[1],    f0[2],
                            clamped,    n_dot_v,       table[0],      table[1],     radiance, radiance,
                            radiance,   irradiance[0], irradiance[1], irradiance[2]
                        };
                        expected = ref::ibl_radiance_specular(in);
                    }
                    else if (light == 1)
                    {
                        expected = times(c_diff, ambient_radiance);
                    }
                    else
                    {
                        expected = scale(brdf_specular(diffuse, f0, roughness, n, v, scale(travel, -1.0)), 0.9);
                    }
                    expect_codes(image, x, y, expected, 2, what);
                }
            }
        }
    }
}

// An HDR texture or vertex color can state a reflectance above 1, which reflects as 1. Past it the light that
// bounces between microfacets would turn negative.
TEST(gpu_shading, a_reflectance_above_1_reflects_as_1)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
    scene.environments.push_back(render_test::uniform_environment(0.5f, pool));
    scene.brdf_table = prep::brdf_table(&pool);
    for (const double reflectance : { 1.0, 3.0 })
    {
        scene.materials.push_back(lit_material({ reflectance, reflectance, 0.5 }, 1.0, 0.8));
        prep::Material sg = lit_material({ 0.9, 0.8, 0.7 }, 0.0, 0.8);
        sg.specular_glossiness = true;
        sg.specular = narrow({ reflectance, reflectance, 0.5 });
        scene.materials.push_back(sg);
    }
    upload(gpu, scene);
    const auto pixels = [&](uint32_t material)
    {
        frame::FrameDesc f = frame_of(48, 32);
        add_draw(f, 0);
        f.draws[0].material = material;
        f.lights.push_back(directional(unit({ 0.3, -0.4, -1.0 }), { 0.5, 0.5, 0.5 }));
        return pixels_of(gpu.render(f));
    };
    for (const uint32_t m : { 0U, 1U })
    {
        const Pixels one = pixels(m);
        const Pixels three = pixels(m + 2);
        ASSERT_TRUE(one.rgba == three.rgba);
    }
}

// An unlit material shows its base color factor times its texture times the vertex color, with
// lights, an environment, emission and a lightmap layer present.
TEST(gpu_shading, unlit)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 24;
    const D3 factor = { 0.9, 0.7, 0.5 };
    const Texel8 code = { 180, 120, 60, 255 };
    const prep::Color16 vertex_color = { 52428, 39321, 65535, 65535 };
    prep::PreparedScene scene;
    prep::PreparedMesh mesh = mesh_of(square(-3.0, 10.0));
    mesh.primitives[0].colors.assign(mesh.primitives[0].positions.size(), vertex_color);
    scene.meshes.push_back(std::move(mesh));
    scene.environments.push_back(render_test::uniform_environment(0.5f, pool));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.images.push_back(constant_image(code, true, false));
    scene.images.push_back(constant_image({ 20, 20, 20, 255 }, true, false));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 }, { 1, 0 } };
    prep::Material m = lit_material(factor, 0.0, 0.5);
    m.unlit = true;
    m.base_color_texture.texture = 0;
    m.emissive = { 1.0f, 1.0f, 1.0f };
    prep::LightmapParams lightmap;
    lightmap.texture.texture = 1;
    append_block(scene.layer_table, lightmap);
    m.layer_mask = 1U << static_cast<uint32_t>(prep::Layer::Lightmap);
    scene.materials.push_back(m);
    upload(gpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, 0);
    frame::Light ambient;
    ambient.type = frame::LightType::Ambient;
    f.lights = { directional(unit({ 0.3, -0.4, -1.0 }), { 2.0, 2.0, 2.0 }), ambient };
    const Pixels image = pixels_of(gpu.render(f));
    const D3 vertex = { vertex_color.r / 65535.0, vertex_color.g / 65535.0, vertex_color.b / 65535.0 };
    const D3 expected = times(times(factor, srgb_unorm(code)), vertex);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            expect_codes(image, x, y, expected, 1, "unlit");
        }
    }
}

// Each feature counts once any material uses it; a texture slot in use has a bindless image.
TEST(gpu_shading, shade_features)
{
    using render::gpu::MaterialRecord;
    ASSERT_TRUE(render::gpu::shade_features({}) == render::gpu::ShadeFeatures{});
    std::vector<MaterialRecord> records(4);
    records[1].flags[0] = render::gpu::MATERIAL_UNLIT;
    records[2].flags[0] = render::gpu::MATERIAL_TANGENTS;
    records[2].flags[1] = 1U;
    records[3].flags[0] = render::gpu::MATERIAL_SPECULAR_GLOSSINESS;
    records[3].occlusion_texture.image = 0;
    const render::gpu::ShadeFeatures all = render::gpu::shade_features(records);
    ASSERT_TRUE(all.unlit && all.specular_glossiness && all.tangents && all.occlusion && all.layers == 1U);
    const render::gpu::ShadeFeatures first = render::gpu::shade_features(std::span(records).first(1));
    ASSERT_TRUE(first == render::gpu::ShadeFeatures{});
}

// Glass shades in transparent fragments only, so its volume costs the opaque pass nothing. A cup of diffuse
// transmission needs one there.
TEST(gpu_shading, opaque_layers)
{
    const auto of = [](std::initializer_list<prep::Layer> layers)
    {
        uint32_t mask = 0;
        for (const prep::Layer layer : layers)
        {
            mask |= 1U << static_cast<uint32_t>(layer);
        }
        return mask;
    };
    using enum prep::Layer;
    prep::Material glass;
    glass.layer_mask = of({ Transmission, Volume, Dispersion, Sheen });
    prep::Material cup;
    cup.layer_mask = of({ Volume, DiffuseTransmission });
    prep::Material both;
    both.layer_mask = of({ Transmission, Volume, DiffuseTransmission });
    using render::gpu::opaque_layers;
    ASSERT_EQ(opaque_layers({}), 0U);
    ASSERT_EQ(opaque_layers(std::vector{ glass }), of({ Sheen }));
    ASSERT_EQ(opaque_layers(std::vector{ cup }), of({ Volume, DiffuseTransmission }));
    ASSERT_EQ(opaque_layers(std::vector{ both }), of({ Volume, DiffuseTransmission }));
    ASSERT_EQ(opaque_layers(std::vector{ glass, cup }), of({ Volume, DiffuseTransmission, Sheen }));
}

// The shading pass compiles a variant per set of material features the scene uses. One backend
// that uploads a scene without unlit materials, then one with, then the first again must switch
// variants each time: a stale variant would draw the unlit material lit, or the lit one through
// a different variant than a fresh backend uses.
TEST(gpu_shading, variants_follow_the_scene)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(8);
    constexpr uint32_t width = 16;
    constexpr uint32_t height = 12;
    const D3 factor = { 0.9, 0.7, 0.5 };
    const auto scene_with = [&](bool unlit)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(square(-3.0, 10.0)));
        scene.environments.push_back(render_test::uniform_environment(0.5f, pool));
        scene.brdf_table = prep::brdf_table(&pool);
        prep::Material m = lit_material(factor, 0.0, 0.5);
        m.unlit = unlit;
        scene.materials.push_back(m);
        return scene;
    };
    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, 0);
    f.lights = { directional(unit({ 0.3, -0.4, -1.0 }), { 2.0, 2.0, 2.0 }) };

    upload(gpu, scene_with(false));
    const Pixels lit = pixels_of(gpu.render(f));
    upload(gpu, scene_with(true));
    const Pixels unlit = pixels_of(gpu.render(f));
    upload(gpu, scene_with(false));
    const Pixels again = pixels_of(gpu.render(f));

    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            expect_codes(unlit, x, y, factor, 1, "unlit");
        }
    }
    ASSERT_TRUE(lit.rgba != unlit.rgba);
    ASSERT_TRUE(again.rgba == lit.rgba);
}

// The lightmap layer multiplies the lit radiance, emission included, by its texel, read on the
// second UV set through its transform. The material's block follows another material's in the
// layer table, whose black lightmap shows if the offset is missed. The same material without
// the layer is unchanged.
TEST(gpu_shading, lightmap)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t size = 32;
    const std::array<std::array<Texel8, 2>, 2> codes = { { { { { 255, 128, 64, 255 }, { 64, 255, 128, 255 } } },
                                                           { { { 128, 64, 255, 255 }, { 200, 200, 200, 255 } } } } };
    // The view is 2 units wide, so the square's set-0 UVs run from 0 to 1 across it.
    Geometry quad = square(-1.0, 1.0);
    prep::PreparedScene scene;
    prep::PreparedMesh mesh = mesh_of(quad);
    // Set 1 swaps u and v.
    mesh.primitives[0].uvs.emplace_back();
    for (const std::array<double, 2> &uv : quad.uvs)
    {
        mesh.primitives[0].uvs[1].emplace_back(static_cast<float>(uv[1]), static_cast<float>(uv[0]));
    }
    scene.meshes.push_back(std::move(mesh));
    scene.images.push_back(rgba8_image(2, 2, true, false, [&](uint32_t x, uint32_t y) { return codes.at(y).at(x); }));
    scene.images.push_back(constant_image({ 0, 0, 0, 255 }, true, false));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 }, { 1, 0 } };
    prep::LightmapParams other;
    other.texture.texture = 1;
    append_block(scene.layer_table, other);
    const std::array<float, 6> transform = { 0.5f, 0.25f, 0.1f, -0.2f, 0.75f, 0.2f };
    prep::LightmapParams params;
    params.texture.texture = 0;
    params.texture.uv_set = 1;
    params.texture.transform = transform;
    append_block(scene.layer_table, params);
    const D3 base_color = { 0.6, 0.5, 0.4 };
    const D3 emissive = { 0.1, 0.05, 0.0 };
    prep::Material plain = lit_material(base_color, 0.0, 0.5);
    plain.emissive = narrow(emissive);
    prep::Material lightmapped = plain;
    lightmapped.layer_mask = 1U << static_cast<uint32_t>(prep::Layer::Lightmap);
    lightmapped.layer_offset = prep::block_words<prep::LightmapParams>();
    scene.materials = { lightmapped, plain };
    upload(gpu, scene);

    const D3 lit = add(emissive, base_color);
    size_t checked = 0;
    for (uint32_t material = 0; material < 2; ++material)
    {
        frame::FrameDesc f = frame_of(size, size, 1.0f);
        add_draw(f, 0);
        f.draws[0].material = material;
        frame::Light ambient;
        ambient.type = frame::LightType::Ambient;
        f.lights.push_back(ambient);
        const Pixels image = pixels_of(gpu.render(f));
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                if (material == 1)
                {
                    expect_codes(image, x, y, lit, 1, "without the layer");
                    continue;
                }
                const double u = (x + 0.5) / size;
                const double v = 1.0 - ((y + 0.5) / size);
                const auto at = [&](size_t k) { return static_cast<double>(transform.at(k)); };
                // Set 1 is (v, u); the sampling coordinate's row runs down from v' = 1.
                const double s = (at(0) * v) + (at(1) * u) + at(2);
                const double t = 1.0 - ((at(3) * v) + (at(4) * u) + at(5));
                // Nearest texels may round either way at a texel edge.
                if (std::abs(s - 0.5) < 0.04 || std::abs(t - 0.5) < 0.04)
                {
                    continue;
                }
                const auto texel = [](double c) { return std::clamp(static_cast<int>(std::floor(c * 2.0)), 0, 1); };
                const Texel8 &code = codes.at(static_cast<size_t>(texel(t))).at(static_cast<size_t>(texel(s)));
                expect_codes(image, x, y, times(lit, srgb_unorm(code)), 1, "lightmap");
                ++checked;
            }
        }
    }
    ASSERT_TRUE(checked > 600);
}

// The record holds every slot prep set, a texture shared by an sRGB and a linear slot taking each
// view of its image, and the texture table every texture's views and sampler.
TEST(gpu_shading, records)
{
    namespace gpu = render::gpu;
    constexpr uint32_t none = 0xFFFFFFFFU;
    prep::PreparedScene scene;
    scene.images.resize(2);
    scene.samplers.resize(2);
    scene.textures = { { 0, 1 }, { 1, 0 }, { 0, 0 } };
    const std::vector<gpu::ImageSlots> images = { { .srgb = 7, .linear = 8 }, { .srgb = none, .linear = 9 } };
    prep::Material m;
    m.base_color = { 0.1f, 0.2f, 0.3f, 0.4f };
    m.emissive = { 0.5f, 0.6f, 0.7f };
    m.ior = 1.4f;
    m.metallic = 0.25f;
    m.roughness = 0.75f;
    m.unlit = true;
    m.specular_glossiness = true;
    m.specular = { 0.9f, 0.8f, 0.7f };
    m.base_color_texture = { .texture = 0, .uv_set = 1, .transform = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f } };
    m.metallic_texture = { .texture = 0, .channel = static_cast<uint32_t>(prep::Channel::B) };
    m.roughness_texture = { .texture = 0, .channel = static_cast<uint32_t>(prep::Channel::G) };
    m.normal_texture = { .texture = 1, .scale = 0.625f };
    m.occlusion_texture = { .texture = 1, .scale = 0.375f };
    m.emissive_texture = { .texture = 2 };
    m.specular_texture = { .texture = 0, .uv_set = 1 };
    m.glossiness_texture = { .texture = 0, .uv_set = 1, .channel = static_cast<uint32_t>(prep::Channel::A) };
    append_block(scene.layer_table, prep::LightmapParams{});
    const uint32_t lightmap_bit = 1U << static_cast<uint32_t>(prep::Layer::Lightmap);
    m.layer_mask = lightmap_bit;
    m.layer_offset = 0;

    const gpu::MaterialRecord r = gpu::material_record(scene, m, images);
    ASSERT_TRUE((r.base_color == std::array<float, 4>{ 0.1f, 0.2f, 0.3f, 0.4f }));
    ASSERT_TRUE((r.emissive_ior == std::array<float, 4>{ 0.5f, 0.6f, 0.7f, 1.4f }));
    ASSERT_TRUE((r.metallic_roughness == std::array<float, 4>{ 0.25f, 0.75f, 0.625f, 0.375f }));
    ASSERT_TRUE((r.specular == std::array<float, 4>{ 0.9f, 0.8f, 0.7f, 0.0f }));
    const uint32_t flags = gpu::MATERIAL_UNLIT | gpu::MATERIAL_SPECULAR_GLOSSINESS |
                           gpu::MATERIAL_GLOSSINESS_IN_SPECULAR | gpu::MATERIAL_TANGENTS;
    ASSERT_TRUE((r.flags == std::array<uint32_t, 4>{ flags, lightmap_bit, 0, 0 }));
    const uint32_t sampler0 = gpu::FIRST_SCENE_SAMPLER;
    const uint32_t sampler1 = gpu::FIRST_SCENE_SAMPLER + 1;
    struct Expected
    {
        const gpu::MaterialSlot *slot;
        uint32_t image;
        uint32_t sampler;
        uint32_t uv_set;
        prep::Channel channel;
    };
    const std::array<Expected, 8> expected = { {
        { &r.base_color_texture, 7, sampler1, 1, prep::Channel::R },
        { &r.metallic_texture, 8, sampler1, 0, prep::Channel::B },
        { &r.roughness_texture, 8, sampler1, 0, prep::Channel::G },
        { &r.emissive_texture, 7, sampler0, 0, prep::Channel::R },
        { &r.normal_texture, 9, sampler0, 0, prep::Channel::R },
        { &r.occlusion_texture, 9, sampler0, 0, prep::Channel::R },
        { &r.specular_texture, 7, sampler1, 1, prep::Channel::R },
        { &r.glossiness_texture, 8, sampler1, 1, prep::Channel::A },
    } };
    for (size_t k = 0; k < expected.size(); ++k)
    {
        const Expected &e = expected.at(k);
        if (e.slot->image != e.image || e.slot->sampler != e.sampler || e.slot->uv_set != e.uv_set ||
            e.slot->channel != static_cast<uint32_t>(e.channel))
        {
            ASSERT_FAIL("slot " + std::to_string(k) + " holds image " + std::to_string(e.slot->image));
        }
    }
    ASSERT_TRUE((r.base_color_texture.u_row == std::array<float, 4>{ 1.0f, 2.0f, 3.0f, 0.0f }));
    ASSERT_TRUE((r.base_color_texture.v_row == std::array<float, 4>{ 4.0f, 5.0f, 6.0f, 0.0f }));

    const std::vector<gpu::TextureRecord> table = gpu::texture_records(scene, images);
    ASSERT_EQ(table.size(), size_t{ 3 });
    const std::array<std::array<uint32_t, 3>, 3> views = {
        { { 7, 8, sampler1 }, { none, 9, sampler0 }, { 7, 8, sampler0 } }
    };
    for (size_t k = 0; k < views.size(); ++k)
    {
        const std::array<uint32_t, 3> got = { table.at(k).srgb, table.at(k).linear, table.at(k).sampler };
        ASSERT_TRUE(got == views.at(k));
    }

    // The glossiness needs its own sample once its coordinates differ from the specular slot's.
    prep::Material apart = m;
    apart.glossiness_texture.transform[2] = 0.5f;
    ASSERT_EQ(
        gpu::material_record(scene, apart, images).flags[0],
        gpu::MATERIAL_UNLIT | gpu::MATERIAL_SPECULAR_GLOSSINESS | gpu::MATERIAL_TANGENTS
    );

    // A coat's normal map needs tangents as the base's does.
    prep::Material coated;
    render_test::add_layer(coated, prep::Layer::Clearcoat, prep::ClearcoatParams{ .factor = 1.0f }, scene);
    ASSERT_EQ(gpu::material_record(scene, coated, images).flags[0], 0U);
    prep::Material mapped;
    render_test::add_layer(
        mapped, prep::Layer::Clearcoat, prep::ClearcoatParams{ .normal_texture = { .texture = 1 }, .factor = 1.0f },
        scene
    );
    ASSERT_EQ(gpu::material_record(scene, mapped, images).flags[0], gpu::MATERIAL_TANGENTS);
    ASSERT_EQ(gpu::untextured(gpu::material_record(scene, mapped, images)).flags[0], 0U);

    // An anisotropy needs them for its direction, with a map or without.
    prep::Material brushed;
    render_test::add_layer(brushed, prep::Layer::Anisotropy, prep::AnisotropyParams{ .strength = 1.0f }, scene);
    ASSERT_EQ(gpu::material_record(scene, brushed, images).flags[0], gpu::MATERIAL_TANGENTS);
    ASSERT_EQ(gpu::untextured(gpu::material_record(scene, brushed, images)).flags[0], gpu::MATERIAL_TANGENTS);

    // References preparation never makes: a linear-only image read as sRGB, and a layer block
    // past the table's end.
    const auto rejects = [&](const prep::Material &bad)
    {
        try
        {
            static_cast<void>(gpu::material_record(scene, bad, images));
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    };
    prep::Material srgb_of_linear = m;
    srgb_of_linear.emissive_texture.texture = 1;
    ASSERT_TRUE(rejects(srgb_of_linear));
    prep::Material past_end = m;
    past_end.layer_offset = static_cast<uint32_t>(scene.layer_table.size()) - 1;
    ASSERT_TRUE(rejects(past_end));

    // Alpha reads the same through either view, so an alpha slot takes the sRGB view of an image
    // preparation gave no linear one.
    prep::Material alpha_of_srgb = m;
    scene.images.resize(3);
    scene.textures.push_back({ 2, 0 });
    const std::vector<gpu::ImageSlots> with_srgb_only = { images[0], images[1], { .srgb = 10 } };
    alpha_of_srgb.glossiness_texture.texture = 3;
    ASSERT_EQ(gpu::material_record(scene, alpha_of_srgb, with_srgb_only).glossiness_texture.image, 10U);
}
