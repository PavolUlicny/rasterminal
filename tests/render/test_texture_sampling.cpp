#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "tests/parity/image_diff.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// The host references need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

// Mip selection and anisotropic filtering on both backends (PLAN 5.13), on a textured floor seen
// in perspective: the level of detail grows with distance, and the footprint stretches along the
// view. Pixels read the texture through an ambient light of 1 and no tone mapping, so a pixel's
// linear value is the filtered texel.
namespace
{
    namespace ref = shared_math_cases::reference;
    using Rgb = std::array<double, 3>;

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
        const platform::Progress::Snapshot s = progress.snapshot();
        ASSERT_EQ(s.done, s.total);
    }

    // An image with tightly packed rows.
    struct Pixels
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> rgba;

        // The pixel's linear RGB.
        [[nodiscard]] Rgb at(uint32_t x, uint32_t y) const
        {
            const size_t i = ((size_t{ y } * width) + x) * 4;
            return { ref::srgb_decode(rgba[i] / 255.0), ref::srgb_decode(rgba[i + 1] / 255.0),
                     ref::srgb_decode(rgba[i + 2] / 255.0) };
        }
    };

    Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        p.rgba.resize(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(p.rgba.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return p;
    }

    double color_distance(const Rgb &a, const Rgb &b)
    {
        return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    }

    Rgb mix(const Rgb &a, const Rgb &b, double t)
    {
        return { a[0] + ((b[0] - a[0]) * t), a[1] + ((b[1] - a[1]) * t), a[2] + ((b[2] - a[2]) * t) };
    }

    // A floor at y = -1 under the eye, which looks down -Z, from `front` to `back` units ahead and
    // `half` to each side. A view ray that descends by beta per unit ahead meets it 1 / beta ahead,
    // so along the view's center column the texture coordinates move per pixel by
    // `texels_per_pixel` / beta level-0 texels across and by `texels_per_pixel` / beta^2 along the
    // view. u grows along +X from `u0` at x = 0, and v along -Z.
    struct Floor
    {
        uint32_t width = 0; // render pixels; odd puts a column of pixel centers at x = 0
        uint32_t height = 0;
        uint32_t texels = 0; // level-0 size
        double texels_per_pixel = 0.0;
        double u0 = 0.0;
        double front = 0.1;
        double back = 0.0;
        double half = 60.0;

        // The view rays' slope change per pixel, on both axes.
        [[nodiscard]] double step() const { return 2.0 * std::tan(static_cast<double>(YFOV) * 0.5) / height; }

        // Texture coordinate units per world unit.
        [[nodiscard]] double scale() const { return texels_per_pixel / (texels * step()); }
    };

    // The sampling coordinates at a point of the render target (pixel centers at half-integers),
    // and their exact derivatives along the target's x and y in level-0 texels.
    struct Footprint
    {
        bool hit = false;
        double s = 0.0;
        double t = 0.0;
        double ux = 0.0;
        double vx = 0.0;
        double uy = 0.0;
        double vy = 0.0;
    };

    Footprint footprint(const Floor &plane, double x, double y)
    {
        const double slope = plane.step();
        const double across = (x - (plane.width * 0.5)) * slope;
        const double beta = (y - (plane.height * 0.5)) * slope;
        Footprint f;
        if (beta <= 0.0)
        {
            return f;
        }
        const double ahead = 1.0 / beta;
        f.hit = ahead >= plane.front && ahead <= plane.back && std::abs(across * ahead) <= plane.half;
        const double k = plane.scale();
        const double n = plane.texels;
        // Sampling t runs down the image, against v.
        f.s = (k * across * ahead) + plane.u0;
        f.t = 1.0 - (k * ahead);
        f.ux = n * k * slope * ahead;
        f.uy = -n * k * across * slope * ahead * ahead;
        f.vy = n * k * slope * ahead * ahead;
        return f;
    }

    // Whether the floor covers every point within two pixels of the pixel's center, so that edge
    // coverage, which the backends round their own ways, cannot reach it.
    bool inside(const Floor &plane, uint32_t px, uint32_t py)
    {
        for (const double dy : { -2.0, 0.0, 2.0 })
        {
            for (const double dx : { -2.0, 0.0, 2.0 })
            {
                if (!footprint(plane, px + 0.5 + dx, py + 0.5 + dy).hit)
                {
                    return false;
                }
            }
        }
        return true;
    }

    // The level of detail at anisotropy 1: log2 of the larger scale factor exactly, and the range
    // Vulkan allows (Image Operations, "Scale Factor Operation"), where each scale factor may be
    // any f with max(|du|, |dv|) <= f <= |du| + |dv| along its axis. Where the footprint is
    // axis-aligned in texture space, as on the view's center column, the three agree.
    struct Lod
    {
        double exact = 0.0;
        double low = 0.0;
        double high = 0.0;
    };

    Lod lod_of(const Footprint &f)
    {
        const double rho_x = std::hypot(f.ux, f.vx);
        const double rho_y = std::hypot(f.uy, f.vy);
        const double low = std::max({ std::abs(f.ux), std::abs(f.vx), std::abs(f.uy), std::abs(f.vy) });
        const double high = std::max(std::abs(f.ux) + std::abs(f.vx), std::abs(f.uy) + std::abs(f.vy));
        return { std::log2(std::max(rho_x, rho_y)), std::log2(low), std::log2(high) };
    }

    double footprint_ratio(const Footprint &f)
    {
        const double rho_x = std::hypot(f.ux, f.vx);
        const double rho_y = std::hypot(f.uy, f.vy);
        return std::max(rho_x, rho_y) / std::min(rho_x, rho_y);
    }

    // How far [low, high] lies from [first, last]: 0 when they overlap.
    double gap(double low, double high, double first, double last)
    {
        return std::max({ 0.0, first - high, low - last });
    }

    // Level colors along edges of the RGB cube, each a corner next to the one before: a blend of
    // two adjacent levels moves one channel, and stays at least 1 away from any other pair's.
    constexpr std::array<std::array<uint8_t, 3>, 8> CHAIN = { { { 255, 0, 0 },
                                                                { 255, 0, 255 },
                                                                { 255, 255, 255 },
                                                                { 255, 255, 0 },
                                                                { 0, 255, 0 },
                                                                { 0, 255, 255 },
                                                                { 0, 0, 255 },
                                                                { 0, 0, 0 } } };

    Rgb chain_color(size_t level)
    {
        const std::array<uint8_t, 3> &c = CHAIN.at(level);
        return { c[0] / 255.0, c[1] / 255.0, c[2] / 255.0 };
    }

    // The nearest point of the chain's polyline: its position, level k plus the blend toward
    // level k + 1, and its distance from `c`.
    struct ChainPoint
    {
        double position = 0.0;
        double off = 0.0;
    };

    ChainPoint on_chain(const Rgb &c, size_t levels)
    {
        ChainPoint best{ 0.0, color_distance(c, chain_color(0)) };
        for (size_t k = 0; k + 1 < levels; ++k)
        {
            const Rgb a = chain_color(k);
            const Rgb b = chain_color(k + 1);
            const Rgb ab = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const double along = ((c[0] - a[0]) * ab[0]) + ((c[1] - a[1]) * ab[1]) + ((c[2] - a[2]) * ab[2]);
            const double t = std::clamp(along / ((ab[0] * ab[0]) + (ab[1] * ab[1]) + (ab[2] * ab[2])), 0.0, 1.0);
            const double off = color_distance(c, mix(a, b, t));
            if (off < best.off)
            {
                best = { static_cast<double>(k) + t, off };
            }
        }
        return best;
    }

    // An sRGB RGBA8 image of `size` with its full chain, texel (x, y) of level k from
    // `texel(k, x, y)`, row 0 at the top.
    template <class F> prep::PreparedImage srgb_image(uint32_t size, F texel)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        prep::lay_out_levels(image, size, size);
        for (size_t k = 0; k < image.levels.size(); ++k)
        {
            const prep::MipLevel &level = image.levels[k];
            for (uint32_t y = 0; y < level.height; ++y)
            {
                for (uint32_t x = 0; x < level.width; ++x)
                {
                    const std::array<uint8_t, 3> c = texel(k, x, y);
                    uint8_t *out = image.texels.data() + level.offset + (((size_t{ y } * level.width) + x) * 4);
                    std::ranges::copy(c, out);
                    out[3] = 255;
                }
            }
        }
        return image;
    }

    // Level k of the mip tests' image is CHAIN[k] throughout.
    prep::PreparedImage chain_image(uint32_t size)
    {
        prep::PreparedImage image = srgb_image(size, [](size_t k, uint32_t, uint32_t) { return CHAIN.at(k); });
        ASSERT_EQ(image.levels.size(), CHAIN.size());
        return image;
    }

    prep::Sampler sampler_of(prep::Filter mag, prep::Filter min, prep::Filter mip, float anisotropy = 1.0f)
    {
        return { .mag = mag,
                 .min = min,
                 .mip = mip,
                 .wrap_u = prep::Wrap::Repeat,
                 .wrap_v = prep::Wrap::Repeat,
                 .anisotropy = anisotropy };
    }

    // The floor with one white material per sampler, each reading `image` as its base color.
    prep::PreparedScene
    floor_scene(const Floor &plane, prep::PreparedImage image, const std::vector<prep::Sampler> &samplers)
    {
        const double k = plane.scale();
        prep::PreparedPrimitive p;
        const auto corner = [&](double x, double ahead)
        {
            p.positions.emplace_back(static_cast<float>(x), -1.0f, static_cast<float>(-ahead));
            p.normals.emplace_back(0.0f, 1.0f, 0.0f);
        };
        corner(-plane.half, plane.front);
        corner(plane.half, plane.front);
        corner(plane.half, plane.back);
        corner(-plane.half, plane.back);
        p.uvs.emplace_back();
        for (const vec3 &q : p.positions)
        {
            p.uvs[0].emplace_back(
                static_cast<float>((k * static_cast<double>(q.x)) + plane.u0),
                static_cast<float>(k * -static_cast<double>(q.z))
            );
        }
        p.indices = { 0, 1, 2, 0, 2, 3 };
        prep::PreparedScene scene;
        scene.meshes.emplace_back();
        scene.meshes[0].primitives.push_back(std::move(p));
        scene.images.push_back(std::move(image));
        for (const prep::Sampler &s : samplers)
        {
            scene.samplers.push_back(s);
            scene.textures.push_back({ 0, static_cast<uint32_t>(scene.samplers.size() - 1) });
            prep::Material m;
            m.base_color = { 1.0f, 1.0f, 1.0f, 1.0f };
            m.metallic = 0.0f;
            m.roughness = 1.0f;
            m.base_color_texture.texture = static_cast<uint32_t>(scene.textures.size() - 1);
            scene.materials.push_back(m);
        }
        return scene;
    }

    // The floor with material `material` over a black background, lit by an ambient light of 1.
    frame::FrameDesc floor_frame(const Floor &plane, uint32_t material)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        frame::View &v = f.view;
        v.projection =
            perspective_reverse_z(YFOV, static_cast<float>(plane.width) / static_cast<float>(plane.height), ZNEAR);
        v.projection_kind = scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = plane.width;
        v.render_height = plane.height;
        v.output_width = plane.width;
        v.output_height = plane.height;
        frame::Draw draw;
        draw.material = material;
        draw.instance_count = 1;
        draw.cull_back = true;
        f.draws.push_back(draw);
        frame::InstanceTransform identity;
        identity.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                          vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        f.instances.push_back(identity);
        f.instance_nodes.push_back(0);
        frame::Light ambient;
        ambient.type = frame::LightType::Ambient;
        f.lights.push_back(ambient);
        return f;
    }

    std::vector<Pixels> render_all(render::Backend &backend, const Floor &plane, const prep::PreparedScene &scene)
    {
        upload(backend, scene);
        std::vector<Pixels> images;
        images.reserve(scene.materials.size());
        for (uint32_t m = 0; m < scene.materials.size(); ++m)
        {
            images.push_back(pixels_of(backend.render(floor_frame(plane, m))));
        }
        return images;
    }

    std::string at(uint32_t x, uint32_t y)
    {
        return std::to_string(x) + "," + std::to_string(y);
    }

    // The mip tests' floor: magnified at the bottom row, level of detail 0.5 three quarters of the
    // way down, above 5 at its far edge.
    constexpr Floor MIP_FLOOR{ .width = 161, .height = 192, .texels = 128, .texels_per_pixel = 0.1, .back = 20.0 };

    // How far, in levels, a backend's level of detail may lie outside the range lod_of allows.
    // The CPU computes the formula in float, so 0.002 is far above its rounding. A GPU may also
    // snap the level of detail to mipmapPrecisionBits of fraction, at least 4 (Limits), which
    // moves it by up to 1/16, and 0.01 more covers its float derivatives and logarithm. Linear
    // mip blends read back through 8-bit sRGB, which moves a blend by up to half a code: 0.0045
    // of a level next to white, so they get 0.006 more.
    struct LodTolerance
    {
        double lod = 0.0;
        double blend = 0.0;
    };

    constexpr double READBACK = 0.006;
    constexpr LodTolerance CPU_LOD{ .lod = 0.002, .blend = 0.002 + READBACK };
    constexpr LodTolerance GPU_LOD{ .lod = (1.0 / 16.0) + 0.01, .blend = (1.0 / 16.0) + 0.01 + READBACK };

    // Linear RGB distance a read-back color may lie from the expected one: 8-bit sRGB moves each
    // channel by at most 0.0045 and a GPU's 8-bit filter weights by 1/256.
    constexpr double COLOR_SLACK = 0.02;

    // A level read back through nearest mip selection covers the levels of detail that
    // ceil(lambda + 0.5) - 1 maps to it.
    std::array<double, 2> lod_range(size_t level, size_t last)
    {
        const double inf = std::numeric_limits<double>::infinity();
        const auto k = static_cast<double>(level);
        return { level == 0 ? -inf : k - 0.5, level == last ? inf : k + 0.5 };
    }

    size_t nearest_level(double lambda, size_t last)
    {
        if (lambda <= 0.0)
        {
            return 0;
        }
        const double d = std::min(lambda, static_cast<double>(last));
        return static_cast<size_t>(std::max(0.0, std::ceil(d + 0.5) - 1.0));
    }

    // The level each pixel shows, by the nearest CHAIN color, which must be within `off`.
    size_t level_at(const Pixels &image, uint32_t x, uint32_t y, double off)
    {
        const Rgb c = image.at(x, y);
        size_t best = 0;
        for (size_t k = 1; k < CHAIN.size(); ++k)
        {
            if (color_distance(c, chain_color(k)) < color_distance(c, chain_color(best)))
            {
                best = k;
            }
        }
        if (color_distance(c, chain_color(best)) > off)
        {
            ASSERT_FAIL("pixel " + at(x, y) + " shows no level's color");
        }
        return best;
    }

    // Nearest mip selection with nearest and linear min filters: each pixel's level against the
    // level the formula gives, anywhere in the range the approximations allow.
    void check_nearest_levels(render::Backend &backend, const LodTolerance &tolerance)
    {
        const Floor &plane = MIP_FLOOR;
        const std::vector<prep::Sampler> samplers = {
            sampler_of(prep::Filter::Nearest, prep::Filter::Nearest, prep::Filter::Nearest),
            sampler_of(prep::Filter::Linear, prep::Filter::Linear, prep::Filter::Nearest),
        };
        const std::vector<Pixels> images =
            render_all(backend, plane, floor_scene(plane, chain_image(plane.texels), samplers));
        const size_t last = CHAIN.size() - 1;
        size_t checked = 0;
        size_t deepest = 0;
        for (size_t m = 0; m < images.size(); ++m)
        {
            for (uint32_t y = 0; y < plane.height; ++y)
            {
                for (uint32_t x = 0; x < plane.width; ++x)
                {
                    if (!inside(plane, x, y))
                    {
                        continue;
                    }
                    const Lod lod = lod_of(footprint(plane, x + 0.5, y + 0.5));
                    const size_t level = level_at(images[m], x, y, COLOR_SLACK);
                    const std::array<double, 2> range = lod_range(level, last);
                    if (gap(lod.low, lod.high, range[0], range[1]) > tolerance.lod)
                    {
                        ASSERT_FAIL(
                            "material " + std::to_string(m) + ": pixel " + at(x, y) + " shows level " +
                            std::to_string(level) + " at level of detail " + std::to_string(lod.exact) + " (" +
                            std::to_string(lod.low) + " to " + std::to_string(lod.high) + ")"
                        );
                    }
                    deepest = std::max(deepest, level);
                    ++checked;
                }
            }
        }
        ASSERT_TRUE(checked > 10000);
        ASSERT_TRUE(deepest >= 5);
    }

    // Linear mip selection: the blend between levels k and k + 1 is frac(d), so a pixel's place
    // along the chain is d, the level of detail clamped to the chain.
    void check_linear_mips(render::Backend &backend, const LodTolerance &tolerance)
    {
        const Floor &plane = MIP_FLOOR;
        const std::vector<prep::Sampler> samplers = {
            sampler_of(prep::Filter::Nearest, prep::Filter::Nearest, prep::Filter::Linear),
            sampler_of(prep::Filter::Linear, prep::Filter::Linear, prep::Filter::Linear),
        };
        const std::vector<Pixels> images =
            render_all(backend, plane, floor_scene(plane, chain_image(plane.texels), samplers));
        const auto last = static_cast<double>(CHAIN.size() - 1);
        size_t blended = 0;
        for (size_t m = 0; m < images.size(); ++m)
        {
            for (uint32_t y = 0; y < plane.height; ++y)
            {
                for (uint32_t x = 0; x < plane.width; ++x)
                {
                    if (!inside(plane, x, y))
                    {
                        continue;
                    }
                    const Lod lod = lod_of(footprint(plane, x + 0.5, y + 0.5));
                    const ChainPoint p = on_chain(images[m].at(x, y), CHAIN.size());
                    if (p.off > COLOR_SLACK)
                    {
                        ASSERT_FAIL("material " + std::to_string(m) + ": pixel " + at(x, y) + " is off the chain");
                    }
                    const double d_low = std::clamp(lod.low, 0.0, last);
                    const double d_high = std::clamp(lod.high, 0.0, last);
                    if (gap(d_low, d_high, p.position, p.position) > tolerance.blend)
                    {
                        ASSERT_FAIL(
                            "material " + std::to_string(m) + ": pixel " + at(x, y) + " blends to level " +
                            std::to_string(p.position) + " at level of detail " + std::to_string(lod.exact) + " (" +
                            std::to_string(lod.low) + " to " + std::to_string(lod.high) + ")"
                        );
                    }
                    const double fraction = p.position - std::floor(p.position);
                    blended += fraction > 0.2 && fraction < 0.8 ? 1U : 0U;
                }
            }
        }
        ASSERT_TRUE(blended > 1000);
    }

    // Level 0 of the magnification test is stripes one texel wide, red and blue; the smaller levels
    // are CHAIN's. On the center column s is 0.75 texels into a red texel, so nearest reads red
    // and linear reads a quarter of the blue neighbor.
    void check_magnification(render::Backend &backend, const LodTolerance &tolerance)
    {
        Floor plane = MIP_FLOOR;
        plane.u0 = 0.75 / plane.texels;
        const prep::PreparedImage image = srgb_image(
            plane.texels,
            [](size_t k, uint32_t x, uint32_t)
            {
                if (k > 0)
                {
                    return CHAIN.at(k);
                }
                return x % 2 == 0 ? std::array<uint8_t, 3>{ 255, 0, 0 } : std::array<uint8_t, 3>{ 0, 0, 255 };
            }
        );
        const std::vector<prep::Sampler> samplers = {
            sampler_of(prep::Filter::Nearest, prep::Filter::Linear, prep::Filter::Nearest),
            sampler_of(prep::Filter::Linear, prep::Filter::Nearest, prep::Filter::Nearest),
        };
        const std::vector<Pixels> images = render_all(backend, plane, floor_scene(plane, image, samplers));
        const Rgb nearest = { 1.0, 0.0, 0.0 };
        const Rgb linear = { 0.75, 0.0, 0.25 };
        const uint32_t x = plane.width / 2;
        for (size_t m = 0; m < images.size(); ++m)
        {
            const bool mag_linear = samplers[m].mag == prep::Filter::Linear;
            std::array<size_t, 2> rows = { 0, 0 }; // magnified, minified
            for (uint32_t y = 0; y < plane.height; ++y)
            {
                if (!inside(plane, x, y))
                {
                    continue;
                }
                const Lod lod = lod_of(footprint(plane, x + 0.5, y + 0.5));
                const bool magnified = lod.exact < -tolerance.lod;
                if (!magnified && (lod.exact < tolerance.lod || lod.exact > 0.5 - tolerance.lod))
                {
                    continue;
                }
                const bool linear_filter = magnified == mag_linear;
                const Rgb &want = linear_filter ? linear : nearest;
                if (color_distance(images[m].at(x, y), want) > COLOR_SLACK)
                {
                    ASSERT_FAIL(
                        "material " + std::to_string(m) + ": row " + std::to_string(y) + " at level of detail " +
                        std::to_string(lod.exact) + " does not read the " + (linear_filter ? "linear" : "nearest") +
                        " filter"
                    );
                }
                ++rows.at(magnified ? 0 : 1);
            }
            ASSERT_TRUE(rows[0] >= 20);
            ASSERT_TRUE(rows[1] >= 5);
        }
    }

    // The anisotropy floor: stripes with a period of PERIOD texels across u, running along the
    // view. At footprint ratio r a pixel on the center column spans r / 16 periods across and
    // r^2 / 16 along, so from ratio 4 a trilinear sample at the larger scale factor averages a
    // whole period to gray while the footprint covers a quarter of one.
    constexpr uint32_t PERIOD = 8;
    constexpr Floor ANISO_FLOOR{
        .width = 256, .height = 192, .texels = 256, .texels_per_pixel = PERIOD / 16.0, .back = 24.0
    };

    double stripe(int64_t texel)
    {
        const auto period = static_cast<int64_t>(PERIOD);
        return ((texel % period) + period) % period < period / 2 ? 1.0 : 0.0;
    }

    // The stripes in sRGB codes `dark` and `light`, with prep's mips.
    prep::PreparedImage stripe_image(uint8_t dark, uint8_t light)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        const uint32_t size = ANISO_FLOOR.texels;
        prep::lay_out_levels(image, size, size);
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const uint8_t c = stripe(x) > 0.5 ? light : dark;
                uint8_t *out = image.texels.data() + (((size_t{ y } * size) + x) * 4);
                out[0] = c;
                out[1] = c;
                out[2] = c;
                out[3] = 255;
            }
        }
        prep::generate_mips(image, { .srgb = true }, nullptr);
        return image;
    }

    // Each pixel's level-0 texels averaged over its square, sampled 16 by 16, through the exact
    // projection; negative where the floor does not cover the pixel safely.
    std::vector<double> ground_truth(const Floor &plane)
    {
        constexpr int samples = 16;
        std::vector<double> truth(size_t{ plane.width } * plane.height, -1.0);
        for (uint32_t y = 0; y < plane.height; ++y)
        {
            for (uint32_t x = 0; x < plane.width; ++x)
            {
                if (!inside(plane, x, y))
                {
                    continue;
                }
                double sum = 0.0;
                for (int j = 0; j < samples; ++j)
                {
                    for (int i = 0; i < samples; ++i)
                    {
                        const Footprint f = footprint(plane, x + ((i + 0.5) / samples), y + ((j + 0.5) / samples));
                        sum += stripe(static_cast<int64_t>(std::floor(f.s * plane.texels)));
                    }
                }
                truth[(size_t{ y } * plane.width) + x] = sum / (samples * samples);
            }
        }
        return truth;
    }

    // Error against the truth and contrast in a band of footprint ratios.
    struct BandStats
    {
        double error = 0.0;    // mean absolute difference in linear red
        double contrast = 0.0; // mean over rows of the mean absolute deviation from the row's mean
        size_t pixels = 0;
    };

    BandStats
    band_stats(const Floor &plane, const Pixels &image, const std::vector<double> &truth, double from, double to)
    {
        BandStats stats;
        size_t rows = 0;
        for (uint32_t y = 0; y < plane.height; ++y)
        {
            std::vector<std::array<double, 2>> row;
            for (uint32_t x = 0; x < plane.width; ++x)
            {
                const double want = truth[(size_t{ y } * plane.width) + x];
                const double ratio = footprint_ratio(footprint(plane, x + 0.5, y + 0.5));
                if (want < 0.0 || ratio < from || ratio >= to)
                {
                    continue;
                }
                row.push_back({ image.at(x, y)[0], want });
            }
            if (row.size() < 16)
            {
                continue;
            }
            double mean = 0.0;
            for (const std::array<double, 2> &p : row)
            {
                stats.error += std::abs(p[0] - p[1]);
                mean += p[0];
            }
            const auto count = static_cast<double>(row.size());
            mean /= count;
            double deviation = 0.0;
            for (const std::array<double, 2> &p : row)
            {
                deviation += std::abs(p[0] - mean);
            }
            stats.contrast += deviation / count;
            stats.pixels += row.size();
            ++rows;
        }
        stats.error /= static_cast<double>(std::max<size_t>(stats.pixels, 1));
        stats.contrast /= static_cast<double>(std::max<size_t>(rows, 1));
        return stats;
    }

    std::vector<prep::Sampler> aniso_samplers()
    {
        return { sampler_of(prep::Filter::Linear, prep::Filter::Linear, prep::Filter::Linear, 1.0f),
                 sampler_of(prep::Filter::Linear, prep::Filter::Linear, prep::Filter::Linear, 8.0f) };
    }

    // The images at anisotropy 1 and 8. lavapipe (Mesa 25.2.8) filters this floor without
    // anisotropy, so its two images are equal byte for byte, which skips the test there. On any
    // other device equal images fail the checks.
    std::vector<Pixels> aniso_images(render::Backend &backend, uint8_t dark, uint8_t light)
    {
        const Floor &plane = ANISO_FLOOR;
        std::vector<Pixels> images =
            render_all(backend, plane, floor_scene(plane, stripe_image(dark, light), aniso_samplers()));
        if (images[0].rgba == images[1].rgba && backend.info().device.starts_with("llvmpipe"))
        {
            SKIP(backend.info().device + " ignores maxAnisotropy");
        }
        return images;
    }

    void check_anisotropy(render::Backend &backend)
    {
        const Floor &plane = ANISO_FLOOR;
        const std::vector<Pixels> images = aniso_images(backend, 0, 255);
        const std::vector<double> truth = ground_truth(plane);
        const BandStats one = band_stats(plane, images[0], truth, 2.0, 8.0);
        const BandStats eight = band_stats(plane, images[1], truth, 2.0, 8.0);
        const BandStats far_one = band_stats(plane, images[0], truth, 8.0, 1e9);
        const BandStats far_eight = band_stats(plane, images[1], truth, 8.0, 1e9);
        ASSERT_TRUE(one.pixels > 5000);
        ASSERT_TRUE(far_one.pixels > 1000);
        // On the CPU, RADV and NVIDIA, 8x errs by at most 0.2 of 1x in the band and keeps at least
        // 1.78 times its contrast.
        ASSERT_TRUE(eight.error < one.error * 0.5);
        ASSERT_TRUE(eight.contrast > one.contrast * 1.5);
        // lavapipe (Mesa 26.2) under-filters at 8x: its stripes alias toward the horizon, and from
        // a footprint ratio of 6 its error exceeds its own 1x image's.
        if (!backend.info().device.starts_with("llvmpipe"))
        {
            ASSERT_TRUE(far_eight.error <= far_one.error);
        }
    }
} // namespace

TEST(texture_sampling, mip_levels_follow_the_formula_on_cpu)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    check_nearest_levels(*cpu, CPU_LOD);
}

TEST(texture_sampling, mip_levels_follow_the_formula_on_gpu)
{
    const gpu_test::GpuBackend gpu;
    check_nearest_levels(*gpu, GPU_LOD);
}

TEST(texture_sampling, linear_mip_blends_on_cpu)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    check_linear_mips(*cpu, CPU_LOD);
}

TEST(texture_sampling, linear_mip_blends_on_gpu)
{
    const gpu_test::GpuBackend gpu;
    check_linear_mips(*gpu, GPU_LOD);
}

TEST(texture_sampling, magnification_switch_on_cpu)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    check_magnification(*cpu, CPU_LOD);
}

TEST(texture_sampling, magnification_switch_on_gpu)
{
    const gpu_test::GpuBackend gpu;
    check_magnification(*gpu, GPU_LOD);
}

// Wherever the GPU's whole allowed range of levels of detail selects one level, the CPU shows
// that level too.
TEST(texture_sampling, mip_selection_agrees)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const Floor &plane = MIP_FLOOR;
    const prep::PreparedScene scene = floor_scene(
        plane, chain_image(plane.texels),
        { sampler_of(prep::Filter::Nearest, prep::Filter::Nearest, prep::Filter::Nearest) }
    );
    const Pixels on_cpu = render_all(*cpu, plane, scene)[0];
    const Pixels on_gpu = render_all(*gpu, plane, scene)[0];
    const size_t last = CHAIN.size() - 1;
    size_t compared = 0;
    for (uint32_t y = 0; y < plane.height; ++y)
    {
        for (uint32_t x = 0; x < plane.width; ++x)
        {
            if (!inside(plane, x, y))
            {
                continue;
            }
            const Lod lod = lod_of(footprint(plane, x + 0.5, y + 0.5));
            const size_t level = nearest_level(lod.low - GPU_LOD.lod, last);
            if (level != nearest_level(lod.high + GPU_LOD.lod, last))
            {
                continue;
            }
            const size_t cpu_level = level_at(on_cpu, x, y, COLOR_SLACK);
            const size_t gpu_level = level_at(on_gpu, x, y, COLOR_SLACK);
            if (cpu_level != gpu_level)
            {
                ASSERT_FAIL(
                    "pixel " + at(x, y) + ": level " + std::to_string(cpu_level) + " on the CPU, " +
                    std::to_string(gpu_level) + " on the GPU"
                );
            }
            ++compared;
        }
    }
    ASSERT_TRUE(compared > 5000);
}

TEST(texture_sampling, anisotropy_approaches_ground_truth_on_cpu)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    check_anisotropy(*cpu);
}

TEST(texture_sampling, anisotropy_approaches_ground_truth_on_gpu)
{
    const gpu_test::GpuBackend gpu;
    check_anisotropy(*gpu);
}

// 8x anisotropic filtering is implementation-defined (PLAN 5.13): the limits are the spread the
// three local drivers show against each other on parity scenes (DECISIONS 4.7). The stripes run
// between codes 64 and 192: at full contrast RADV and NVIDIA already differ by mean 1.16.
TEST(texture_sampling, anisotropy_agrees_loosely)
{
    const gpu_test::GpuBackend gpu;
    if (gpu->info().device.starts_with("llvmpipe"))
    {
        SKIP("lavapipe's 8x filter is not one the other drivers agree with");
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const Floor &plane = ANISO_FLOOR;
    const Pixels on_cpu = aniso_images(*cpu, 64, 192)[1];
    const Pixels on_gpu = aniso_images(*gpu, 64, 192)[1];
    const parity::DiffStats stats = parity::compare(
        { plane.width, plane.height, on_cpu.rgba.data() }, { plane.width, plane.height, on_gpu.rgba.data() }, nullptr
    );
    constexpr parity::Limits limits{ .mean = 1.0, .p99 = 20.0, .share = 0.006 };
    if (!parity::within(stats, limits))
    {
        ASSERT_FAIL(
            "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
            std::to_string(stats.share)
        );
    }
}
