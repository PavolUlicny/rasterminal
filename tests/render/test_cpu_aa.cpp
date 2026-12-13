#include "tests/test.h"

#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/backend.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"
#include "src/render/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define RASTERMINAL_TEST_SANITIZED_HEAP 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define RASTERMINAL_TEST_SANITIZED_HEAP 1
#endif
#endif

#ifdef RASTERMINAL_TEST_SANITIZED_HEAP
// The ASan and TSan runtimes of GCC and Clang all export it; GCC ships no header declaring it.
extern "C" std::size_t __sanitizer_get_current_allocated_bytes();
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

// The references repeat the kernels' float arithmetic and need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using render::cpu::SharedFn;
    using Pixel = std::array<uint8_t, 4>;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr uint32_t TILE = render::cpu::TILE_SIZE;

    const render::cpu::Kernels &kernels(render::CpuIsa isa = render::CpuIsa::Best)
    {
        const platform::Expected<const render::cpu::Kernels *, std::string> k = render::cpu::select_kernels(isa);
        if (!k)
        {
            ASSERT_FAIL(k.error());
        }
        return **k;
    }

    // A shared function of the best level's scalar compilation, at one point.
    float shared(SharedFn fn, std::initializer_list<float> args)
    {
        std::vector<float> in(args);
        float out = 0.0f;
        render::cpu::SharedArrays arrays;
        for (size_t i = 0; i < in.size(); ++i)
        {
            arrays.in.at(i) = &in[i];
        }
        arrays.out[0] = &out;
        arrays.count = 1;
        kernels().shared_scalar(fn, arrays);
        return out;
    }

    int code_of_encoded(float e)
    {
        return static_cast<int>(shared(SharedFn::Unorm8Code, { e }));
    }

    // The 8-bit sRGB code of a linear display value, as the composite encodes it.
    int code_of_display(float display)
    {
        return code_of_encoded(shared(SharedFn::SrgbEncode, { std::clamp(display, 0.0f, 1.0f) }));
    }

    // The linear display value of 8-bit sRGB code `code`, which encodes back to that code.
    float linear_of(int code)
    {
        return static_cast<float>(std::pow(((code / 255.0) + 0.055) / 1.055, 2.4));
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
    }

    std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    bool has_pass(const render::FrameStats &stats, const std::string &name)
    {
        return std::ranges::any_of(stats.passes, [&name](const render::PassTime &p) { return p.pass == name; });
    }

    int worst_difference(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
    {
        int worst = 0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            worst = std::max(worst, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
        }
        return worst;
    }

    std::optional<size_t> heap_bytes()
    {
#ifdef RASTERMINAL_TEST_SANITIZED_HEAP
        return __sanitizer_get_current_allocated_bytes();
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
        const struct mallinfo2 info = mallinfo2();
        return info.uordblks + info.hblkhd;
#else
        return std::nullopt;
#endif
    }

    // The eye at the origin looking down -Z, a solid sRGB `background`, no tone mapping, no lights
    // and no environment, at an output of width x height and supersample `factor`.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, uint32_t factor, vec3 background = {})
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { background, background };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = perspective_reverse_z(YFOV, aspect, ZNEAR);
        v.projection_kind = scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.supersample = factor;
        v.output_width = width;
        v.output_height = height;
        v.render_width = width * factor;
        v.render_height = height * factor;
        return f;
    }

    void set_factor(frame::FrameDesc &f, uint32_t factor)
    {
        f.view.supersample = factor;
        f.view.render_width = f.view.output_width * factor;
        f.view.render_height = f.view.output_height * factor;
    }

    // Turned by `radians` about +Z, then moved by `at`.
    frame::InstanceTransform placed(float radians, vec3 at, float scale = 1.0f)
    {
        const float c = std::cos(radians) * scale;
        const float s = std::sin(radians) * scale;
        frame::InstanceTransform t;
        t.rows[0] = { c, -s, 0.0f, at.x };
        t.rows[1] = { s, c, 0.0f, at.y };
        t.rows[2] = { 0.0f, 0.0f, scale, at.z };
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
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A square at depth 0 facing +Z, x and y in [-half, half].
    prep::PreparedPrimitive square(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, -half, 0.0f }, { half, -half, 0.0f }, { half, half, 0.0f }, { -half, half, 0.0f } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // A unit sphere at the origin with outward normals, counterclockwise from outside.
    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p;
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = std::numbers::pi * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * std::numbers::pi * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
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

    prep::Material unlit(vec3 color)
    {
        prep::Material m;
        m.base_color = { color.x, color.y, color.z, 1.0f };
        m.unlit = true;
        return m;
    }

    prep::Material lit(vec3 color, float metallic, float roughness)
    {
        prep::Material m;
        m.base_color = { color.x, color.y, color.z, 1.0f };
        m.metallic = metallic;
        m.roughness = roughness;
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

    // A white unlit square turned 0.3 radians, 3 units ahead, filling about half the frame's
    // height, on black.
    prep::PreparedScene square_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(square(1.0f)));
        scene.materials.push_back(unlit({ 1.0f, 1.0f, 1.0f }));
        return scene;
    }

    frame::FrameDesc square_frame(uint32_t width, uint32_t height, uint32_t factor)
    {
        frame::FrameDesc f = frame_of(width, height, factor);
        add_draw(f, 0, 0, placed(0.3f, { 0.1f, -0.05f, -3.0f }));
        return f;
    }

    // Lit spheres, a turned square and a pane of glass in front of a gradient, for the
    // determinism and agreement tests.
    prep::PreparedScene busy_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(sphere(16, 32)));
        scene.meshes.push_back(mesh_of(square(1.0f)));
        prep::Material glass = unlit({ 0.2f, 0.6f, 0.9f });
        glass.base_color.w = 0.45f;
        glass.alpha_class = prep::AlphaClass::Blend;
        scene.materials = { lit({ 0.8f, 0.3f, 0.2f }, 0.0f, 0.5f), lit({ 0.9f, 0.9f, 0.85f }, 1.0f, 0.3f),
                            unlit({ 0.95f, 0.8f, 0.3f }), glass };
        return scene;
    }

    frame::FrameDesc busy_frame(uint32_t width, uint32_t height, uint32_t factor)
    {
        frame::FrameDesc f = frame_of(width, height, factor);
        f.look.background = frame::Background::Gradient;
        f.look.background_colors = { vec3{ 0.15f, 0.2f, 0.35f }, vec3{ 0.6f, 0.55f, 0.5f } };
        f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
        add_draw(f, 0, 0, placed(0.0f, { -0.9f, 0.2f, -4.0f }, 0.9f));
        add_draw(f, 0, 1, placed(0.0f, { 0.8f, -0.3f, -3.5f }, 0.7f));
        add_draw(f, 1, 2, placed(0.45f, { 0.2f, 0.6f, -5.0f }, 0.8f));
        add_draw(f, 1, 3, placed(-0.2f, { -0.3f, -0.4f, -2.5f }, 0.6f), frame::DrawClass::Blend);
        f.lights.push_back(directional({ 0.3f, -0.6f, -1.0f }, 3.0f));
        f.lights.push_back(ambient(0.3f));
        return f;
    }

    // One tile's radiance planes (r, g, b, then tr) for composite_tile, from `l(x, y)` and
    // `covered(x, y)`: covered pixels carry radiance and T = 0, others L = 0 and T = 1, as
    // shade_tile leaves them.
    struct TileInput
    {
        std::vector<float> planes = std::vector<float>(size_t{ render::cpu::TILE_PIXELS } * 4, 0.0f);
        std::vector<uint32_t> instance = std::vector<uint32_t>(render::cpu::TILE_PIXELS, render::cpu::NO_GEOMETRY);

        [[nodiscard]] render::cpu::TileRadiance radiance()
        {
            constexpr size_t n = render::cpu::TILE_PIXELS;
            return {
                .r = planes.data(), .g = planes.data() + n, .b = planes.data() + (2 * n), .tr = planes.data() + (3 * n)
            };
        }
    };

    template <class Color, class Covered> TileInput tile_input(Color color, Covered covered)
    {
        TileInput in;
        constexpr size_t n = render::cpu::TILE_PIXELS;
        for (uint32_t y = 0; y < TILE; ++y)
        {
            for (uint32_t x = 0; x < TILE; ++x)
            {
                const size_t i = (size_t{ y } * TILE) + x;
                const bool on = covered(x, y);
                const std::array<float, 3> c = color(x, y);
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    in.planes[(ch * n) + i] = on ? c.at(ch) : 0.0f;
                }
                in.planes[(3 * n) + i] = on ? 0.0f : 1.0f;
                in.instance[i] = on ? 0U : render::cpu::NO_GEOMETRY;
            }
        }
        return in;
    }

    // An output frame for one 32 x 32 render tile at `factor`, writing RGBA8 to `image`.
    struct OneTile
    {
        std::vector<int32_t> table = std::vector<int32_t>(render::cpu::ENCODE_BUCKETS);
        std::vector<uint8_t> image;
        render::cpu::ShadeFrame frame;

        OneTile(uint32_t factor, render::BackgroundMode mode)
        {
            kernels().fill_encode_table(table.data());
            const uint32_t size = TILE / factor;
            image.assign(size_t{ size } * size * 4, 0);
            frame.background.mode = mode;
            frame.background.tone_mapper = frame::ToneMapper::None;
            frame.width = TILE;
            frame.height = TILE;
            frame.output.supersample = factor;
            frame.output.width = size;
            frame.output.height = size;
            frame.output.pixels = image.data();
            frame.output.stride = size_t{ size } * 4;
            frame.output.encode_table = table.data();
            frame.output.transparent = mode == render::BackgroundMode::Transparent;
        }

        void run(TileInput &in) const
        {
            const render::cpu::TileJob tile{ .instance = in.instance.data() };
            const render::cpu::Kernels &k = kernels();
            k.composite_tile(frame, tile, in.radiance());
            k.average_tile(frame, tile, in.radiance());
        }

        [[nodiscard]] Pixel at(uint32_t x, uint32_t y) const
        {
            const uint8_t *p = image.data() + (((size_t{ y } * frame.output.width) + x) * 4);
            return { p[0], p[1], p[2], p[3] };
        }
    };

    // The encoded word of an encoded color (tasks/4.7-aa-common.md 3.1).
    int32_t encoded_word(float r, float g, float b)
    {
        const auto field = [](float e, float top) { return static_cast<uint32_t>(std::floor((e * top) + 0.5f)); };
        return static_cast<int32_t>(field(r, 2047.0f) | (field(g, 2047.0f) << 11U) | (field(b, 1023.0f) << 22U));
    }

    std::array<float, 3> decoded(int32_t bits)
    {
        const auto word = static_cast<uint32_t>(bits);
        return { static_cast<float>(word & 0x7ffU) / 2047.0f, static_cast<float>((word >> 11U) & 0x7ffU) / 2047.0f,
                 static_cast<float>(word >> 22U) / 1023.0f };
    }

    // FXAA of tasks/4.7-aa-common.md 3.3 and 3.4 written out a pixel at a time, with the shared
    // functions of the best level's scalar compilation, and what each pixel's evaluation took.
    struct FxaaReference
    {
        uint32_t width;
        uint32_t height;
        std::span<const int32_t> plane;

        struct Result
        {
            std::array<float, 3> color{};
            bool filtered = false;
            bool horizontal = false;
            bool pair_n = false;
            bool all_steps = false;
        };

        [[nodiscard]] float texel_luma(int32_t x, int32_t y) const
        {
            x = std::clamp(x, 0, static_cast<int32_t>(width) - 1);
            y = std::clamp(y, 0, static_cast<int32_t>(height) - 1);
            const std::array<float, 3> c = decoded(plane[(static_cast<size_t>(y) * width) + static_cast<size_t>(x)]);
            return shared(SharedFn::FxaaLuma, { c[0], c[1], c[2] });
        }

        // The fetch at (hx / 2, hy / 2) texels.
        [[nodiscard]] float fetch(int32_t hx, int32_t hy) const
        {
            const auto lo = [](int32_t h) { return static_cast<int32_t>(std::floor(h / 2.0)); };
            const auto hi = [](int32_t h) { return static_cast<int32_t>(std::ceil(h / 2.0)); };
            const bool along_x = hx % 2 != 0;
            const bool along_y = hy % 2 != 0;
            if (!along_x && !along_y)
            {
                return texel_luma(hx / 2, hy / 2);
            }
            if (!along_y)
            {
                return (texel_luma(lo(hx), hy / 2) + texel_luma(hi(hx), hy / 2)) * 0.5f;
            }
            if (!along_x)
            {
                return (texel_luma(hx / 2, lo(hy)) + texel_luma(hx / 2, hi(hy))) * 0.5f;
            }
            return ((texel_luma(lo(hx), lo(hy)) + texel_luma(hi(hx), lo(hy))) +
                    (texel_luma(lo(hx), hi(hy)) + texel_luma(hi(hx), hi(hy)))) *
                   0.25f;
        }

        [[nodiscard]] Result at(int32_t x, int32_t y) const
        {
            Result out;
            const auto texel = [&](int32_t tx, int32_t ty)
            {
                tx = std::clamp(tx, 0, static_cast<int32_t>(width) - 1);
                ty = std::clamp(ty, 0, static_cast<int32_t>(height) - 1);
                return decoded(plane[(static_cast<size_t>(ty) * width) + static_cast<size_t>(tx)]);
            };
            out.color = texel(x, y);
            const float m = texel_luma(x, y);
            const float n = texel_luma(x, y - 1);
            const float s = texel_luma(x, y + 1);
            const float e = texel_luma(x + 1, y);
            const float w = texel_luma(x - 1, y);
            const float nw = texel_luma(x - 1, y - 1);
            const float ne = texel_luma(x + 1, y - 1);
            const float sw = texel_luma(x - 1, y + 1);
            const float se = texel_luma(x + 1, y + 1);
            const float range = shared(SharedFn::FxaaRange, { m, n, s, e, w });
            if (range == 0.0f)
            {
                return out;
            }
            out.filtered = true;
            out.horizontal = shared(SharedFn::FxaaOrientation, { m, n, s, e, w, nw, ne, sw, se }) >= 0.0f;
            const float subpixel = shared(SharedFn::FxaaSubpixel, { m, n, s, e, w, nw, ne, sw, se, range });
            const float pn = out.horizontal ? n : w;
            const float ps = out.horizontal ? s : e;
            const float gradient_n = pn - m;
            const float gradient_s = ps - m;
            out.pair_n = std::abs(gradient_n) >= std::abs(gradient_s);
            const float gradient = std::max(std::abs(gradient_n), std::abs(gradient_s));
            const float pair = out.pair_n ? pn : ps;
            const int32_t side = out.pair_n ? -1 : 1;
            const float half = (m + pair) * 0.5f;
            const float threshold = gradient * 0.25f;
            const float center = m - half;
            const auto end_at = [&](float u)
            {
                const auto along = static_cast<int32_t>(u * 2.0f);
                return out.horizontal ? fetch((2 * x) + along, (2 * y) + side) - half
                                      : fetch((2 * x) + side, (2 * y) + along) - half;
            };
            constexpr std::array<float, 5> steps = { 1.0f, 1.5f, 2.0f, 4.0f, 12.0f };
            float u_n = -steps[0];
            float u_p = steps[0];
            float end_n = end_at(u_n);
            float end_p = end_at(u_p);
            bool done_n = std::abs(end_n) >= threshold;
            bool done_p = std::abs(end_p) >= threshold;
            for (size_t k = 1; k <= 4; ++k)
            {
                if (!done_n)
                {
                    u_n -= steps.at(k);
                }
                if (!done_p)
                {
                    u_p += steps.at(k);
                }
                if (done_n && done_p)
                {
                    break;
                }
                if (k == 4)
                {
                    out.all_steps = true;
                    break;
                }
                if (!done_n)
                {
                    end_n = end_at(u_n);
                    done_n = std::abs(end_n) >= threshold;
                }
                if (!done_p)
                {
                    end_p = end_at(u_p);
                    done_p = std::abs(end_p) >= threshold;
                }
            }
            const float offset = shared(SharedFn::FxaaOffset, { -u_n, u_p, end_n, end_p, center, subpixel });
            const std::array<float, 3> across = out.horizontal ? texel(x, y + side) : texel(x + side, y);
            for (size_t c = 0; c < 3; ++c)
            {
                out.color.at(c) = out.color.at(c) + ((across.at(c) - out.color.at(c)) * offset);
            }
            return out;
        }
    };

    // Runs the FXAA kernel over an encoded plane of width x height, without dithering.
    std::vector<uint8_t> fxaa_image(std::vector<int32_t> &plane, uint32_t width, uint32_t height)
    {
        std::vector<uint8_t> image(size_t{ width } * height * 4, 0);
        render::cpu::Output o;
        o.width = width;
        o.height = height;
        o.pixels = image.data();
        o.stride = size_t{ width } * 4;
        o.encoded = plane.data();
        for (uint32_t y = 0; y < height; y += TILE)
        {
            for (uint32_t x = 0; x < width; x += TILE)
            {
                kernels().fxaa_tile(o, x, y);
            }
        }
        return image;
    }

    // The tables of FXAA's encoded word (shading.h) for level `k`.
    struct WordTables
    {
        std::vector<int32_t> rg = std::vector<int32_t>(render::cpu::WORD_RG_TABLE.buckets());
        std::vector<int32_t> b = std::vector<int32_t>(render::cpu::WORD_B_TABLE.buckets());

        explicit WordTables(const render::cpu::Kernels &k) { k.fill_word_tables(rg.data(), b.data()); }

        void use(render::cpu::Output &o) const
        {
            o.word_rg_table = rg.data();
            o.word_b_table = b.data();
        }
    };
} // namespace

// Factor 1 without FXAA composites straight to the output, with and without dithering, and an
// earlier supersampled or FXAA frame of the backend changes none of its bytes.
TEST(cpu_aa, identity_at_1)
{
    const prep::PreparedScene scene = busy_scene();
    platform::ThreadPool pool(4);
    for (const bool dither : { false, true })
    {
        frame::FrameDesc f = busy_frame(150, 100, 1);
        f.look.dither = dither;
        const std::unique_ptr<render::Backend> fresh = cpu_backend(pool);
        upload(*fresh, scene);
        const std::vector<uint8_t> first = bytes_of(fresh->render(f));
        ASSERT_FALSE(has_pass(fresh->stats(), "average"));
        ASSERT_FALSE(has_pass(fresh->stats(), "fxaa"));
        frame::FrameDesc other = f;
        set_factor(other, 3);
        other.look.fxaa = true;
        static_cast<void>(fresh->render(other));
        ASSERT_TRUE(has_pass(fresh->stats(), "average"));
        ASSERT_TRUE(has_pass(fresh->stats(), "fxaa"));
        ASSERT_TRUE(bytes_of(fresh->render(f)) == first);
    }
}

// A flat color gives every pixel its factor-1 code at every factor with FXAA, through the
// background's runs and through covered ones. The colors sit at code centers, which the 11-bit
// store before FXAA cannot move across a code boundary.
TEST(cpu_aa, flat)
{
    constexpr uint32_t width = 50;
    constexpr uint32_t height = 37;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(10.0f)));
    scene.materials.push_back(unlit({ linear_of(120), linear_of(190), linear_of(60) }));
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const bool covered : { false, true })
    {
        frame::FrameDesc f = frame_of(width, height, 1, { 0.4f, 0.6f, 0.2f });
        if (covered)
        {
            add_draw(f, 0, 0, placed(0.0f, { 0.0f, 0.0f, -2.0f }));
        }
        const std::vector<uint8_t> plain = bytes_of(cpu->render(f));
        ASSERT_TRUE(std::ranges::all_of(
            std::views::iota(size_t{ 0 }, plain.size()), [&](size_t i) { return plain[i] == plain[i % 4]; }
        ));
        f.look.fxaa = true;
        for (const uint32_t factor : { 1U, 2U, 3U, 4U })
        {
            set_factor(f, factor);
            if (bytes_of(cpu->render(f)) != plain)
            {
                ASSERT_FAIL("factor " + std::to_string(factor) + (covered ? " covered" : " background"));
            }
        }
    }
}

// Each output pixel at factor 2 is the mean of its four samples in linear values, summed in
// the order of tasks/4.7-aa-common.md 3.2, then encoded.
TEST(cpu_aa, box_average)
{
    const std::array<float, 3> light = { 0.9f, 0.62f, 0.47f };
    const std::array<float, 3> dark = { 0.03f, 0.21f, 0.11f };
    const auto color_at = [&](uint32_t x, uint32_t y) { return (x + y) % 2 == 0 ? dark : light; };
    TileInput in = tile_input(color_at, [](uint32_t, uint32_t) { return true; });
    OneTile out(2, render::BackgroundMode::Color);
    out.run(in);
    for (uint32_t y = 0; y < TILE / 2; ++y)
    {
        for (uint32_t x = 0; x < TILE / 2; ++x)
        {
            const Pixel got = out.at(x, y);
            for (size_t c = 0; c < 3; ++c)
            {
                float sum = 0.0f;
                for (uint32_t j = 0; j < 2; ++j)
                {
                    for (uint32_t i = 0; i < 2; ++i)
                    {
                        sum += color_at((2 * x) + i, (2 * y) + j).at(c);
                    }
                }
                ASSERT_EQ(static_cast<int>(got.at(c)), code_of_display(sum * 0.25f));
            }
            ASSERT_EQ(static_cast<int>(got[3]), 255);
        }
    }
}

// Blocks half covered by a color over a transparent background store the color straight and half
// coverage; empty blocks store 0.
TEST(cpu_aa, transparent_average)
{
    const std::array<float, 3> color = { 0.7f, 0.35f, 0.1f };
    TileInput in = tile_input(
        [&](uint32_t, uint32_t) { return color; }, [](uint32_t x, uint32_t y) { return y < TILE / 2 && x % 2 == 0; }
    );
    OneTile out(2, render::BackgroundMode::Transparent);
    out.run(in);
    for (uint32_t y = 0; y < TILE / 2; ++y)
    {
        for (uint32_t x = 0; x < TILE / 2; ++x)
        {
            const Pixel got = out.at(x, y);
            if (y >= TILE / 4)
            {
                ASSERT_TRUE(got == (Pixel{ 0, 0, 0, 0 }));
                continue;
            }
            for (size_t c = 0; c < 3; ++c)
            {
                // sum(P) / sum(alpha) = (c + c) / 2.
                ASSERT_EQ(static_cast<int>(got.at(c)), code_of_display((color.at(c) + color.at(c)) / 2.0f));
            }
            ASSERT_EQ(static_cast<int>(got[3]), 128);
        }
    }
}

// The composite's 8-bit pixels and FXAA's encoded word give each channel or field the code of the
// level's own floor(srgb_encode(saturate(x)) * top + 0.5) through their tables, where the
// composite writes at factor 1 and where the average does: for every float of
// [WORD_RG_TABLE.floor, 1], which holds the blue and 8-bit tables' ranges, and for inputs saturate
// clamps. Builds without NDEBUG take every 61st float of the range, since their unoptimized
// kernels need minutes for all of it.
TEST(cpu_aa, encode_tables_match_shared_encode)
{
    using render::cpu::Kernels;
    constexpr size_t pixels = render::cpu::TILE_PIXELS;
#ifdef NDEBUG
    constexpr uint32_t step = 1;
#else
    constexpr uint32_t step = 61;
#endif
    const auto next_up = [](float x, int32_t steps) { return std::bit_cast<float>(std::bit_cast<int32_t>(x) + steps); };
    constexpr float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> specials = { 0.0f,
                                          -0.0f,
                                          -1e-30f,
                                          -0.5f,
                                          -inf,
                                          next_up(1.0f, 1),
                                          1.5f,
                                          65504.0f,
                                          inf,
                                          std::numeric_limits<float>::quiet_NaN(),
                                          -std::numeric_limits<float>::quiet_NaN(),
                                          std::numeric_limits<float>::denorm_min(),
                                          1e-30f,
                                          next_up(render::cpu::WORD_RG_TABLE.floor, -1),
                                          next_up(render::cpu::WORD_B_TABLE.floor, -1) };
    const auto first = std::bit_cast<uint32_t>(render::cpu::WORD_RG_TABLE.floor);
    const auto last = std::bit_cast<uint32_t>(1.0f);

    for (const Kernels *k : render::cpu::compiled_kernels())
    {
        if (!render::cpu::level_runs(k->level))
        {
            continue;
        }
        const WordTables tables(*k);
        std::vector<int32_t> table(render::cpu::ENCODE_BUCKETS);
        k->fill_encode_table(table.data());
        std::vector<float> planes(pixels * 4, 0.0f);
        std::vector<float> clamped(pixels);
        std::vector<float> encoded(pixels);
        std::vector<uint32_t> instance(pixels, 0);
        std::vector<int32_t> composited(pixels);
        std::vector<int32_t> averaged(pixels);
        std::vector<uint8_t> composited_pixels(pixels * 4);
        std::vector<uint8_t> averaged_pixels(pixels * 4);
        render::cpu::ShadeFrame f;
        f.background.mode = render::BackgroundMode::Color;
        f.background.tone_mapper = frame::ToneMapper::None;
        f.width = TILE;
        f.height = TILE;
        render::cpu::Output &o = f.output;
        o.width = TILE;
        o.height = TILE;
        o.stride = size_t{ TILE } * 4;
        o.encode_table = table.data();
        tables.use(o);
        const render::cpu::TileJob tile{ .instance = instance.data() };
        const render::cpu::TileRadiance radiance{ .r = planes.data(),
                                                  .g = planes.data() + pixels,
                                                  .b = planes.data() + (pixels * 2),
                                                  .tr = planes.data() + (pixels * 3) };
        render::cpu::SharedArrays arrays;
        arrays.in[0] = clamped.data();
        arrays.out[0] = encoded.data();
        arrays.count = pixels;
        size_t special = 0;
        uint64_t bits = first;
        while (special < specials.size() || bits <= last)
        {
            // Each tile's values in red, green and blue alike.
            for (size_t i = 0; i < pixels; ++i)
            {
                float x = 1.0f;
                if (special < specials.size())
                {
                    x = specials[special++];
                }
                else if (bits <= last)
                {
                    x = std::bit_cast<float>(static_cast<uint32_t>(bits));
                    bits += step;
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    planes[(c * pixels) + i] = x;
                }
                const float low = x > 0.0f ? x : 0.0f;
                clamped[i] = low < 1.0f ? low : 1.0f;
            }
            k->shared_wide(SharedFn::SrgbEncode, arrays);
            o.encoded = composited.data();
            k->composite_tile(f, tile, radiance);
            o.encoded = averaged.data();
            k->average_tile(f, tile, radiance);
            o.encoded = nullptr;
            o.pixels = composited_pixels.data();
            k->composite_tile(f, tile, radiance);
            o.pixels = averaged_pixels.data();
            k->average_tile(f, tile, radiance);
            for (size_t i = 0; i < pixels; ++i)
            {
                const auto rg = static_cast<uint32_t>(std::floor((encoded[i] * 2047.0f) + 0.5f));
                const auto b = static_cast<uint32_t>(std::floor((encoded[i] * 1023.0f) + 0.5f));
                const uint32_t want = rg | (rg << 11U) | (b << 22U);
                const auto code = static_cast<uint8_t>(std::floor((encoded[i] * 255.0f) + 0.5f));
                const auto input = [&] {
                    return std::string(render::cpu::level_name(k->level)) + ": " +
                           std::to_string(std::bit_cast<uint32_t>(planes[i]));
                };
                for (const int32_t word : { composited[i], averaged[i] })
                {
                    if (static_cast<uint32_t>(word) != want)
                    {
                        ASSERT_FAIL(
                            input() + " gives word " + std::to_string(static_cast<uint32_t>(word)) + ", not " +
                            std::to_string(want)
                        );
                    }
                }
                for (const std::vector<uint8_t> *image : { &composited_pixels, &averaged_pixels })
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        if ((*image)[(i * 4) + c] != code)
                        {
                            ASSERT_FAIL(
                                input() + " gives code " + std::to_string((*image)[(i * 4) + c]) + ", not " +
                                std::to_string(code)
                            );
                        }
                    }
                }
            }
        }
    }
}

// Factor 3 at a size whose blocks straddle tile edges both ways: the tiles' averages and the seam
// passes together equal a reference that averages the full frame of samples, opaque and
// transparent, into pixels and into the encoded and alpha planes FXAA reads.
TEST(cpu_aa, seams)
{
    constexpr uint32_t factor = 3;
    // 5 x 4 tiles: edges at 32, 64 and 128 straddle blocks, 96 does not.
    constexpr uint32_t out_width = 50;
    constexpr uint32_t out_height = 41;
    constexpr uint32_t width = out_width * factor;
    constexpr uint32_t height = out_height * factor;
    constexpr uint32_t tiles_x = (width + TILE - 1) / TILE;
    constexpr uint32_t tiles_y = (height + TILE - 1) / TILE;
    static_assert(render::cpu::seam_count(tiles_x) == 3 && render::cpu::seam_count(tiles_y) == 2);
    const render::cpu::Kernels &k = kernels();
    std::vector<int32_t> table(render::cpu::ENCODE_BUCKETS);
    k.fill_encode_table(table.data());
    const WordTables tables(k);
    // Samples in [0, 1] from a hash, and coverage 0, 1 or between.
    const auto sample = [](uint32_t x, uint32_t y, uint32_t c)
    {
        uint32_t h = (x * 73856093U) ^ (y * 19349663U) ^ (c * 83492791U);
        h ^= h >> 13U;
        h *= 0x5bd1e995U;
        h ^= h >> 15U;
        return static_cast<float>(h % 1001U) / 1000.0f;
    };
    for (const bool transparent : { false, true })
    {
        for (const bool fxaa : { false, true })
        {
            const uint32_t channels = transparent ? 4 : 3;
            std::vector<uint8_t> image(size_t{ out_width } * out_height * 4, 0);
            std::vector<int32_t> encoded(size_t{ out_width } * out_height, 0);
            std::vector<uint8_t> alpha(size_t{ out_width } * out_height, 0);
            render::cpu::ShadeFrame f;
            f.background.mode = transparent ? render::BackgroundMode::Transparent : render::BackgroundMode::Color;
            f.width = width;
            f.height = height;
            render::cpu::Output &o = f.output;
            o.supersample = factor;
            o.width = out_width;
            o.height = out_height;
            o.pixels = image.data();
            o.stride = size_t{ out_width } * 4;
            o.encode_table = table.data();
            o.transparent = transparent;
            o.encoded = fxaa ? encoded.data() : nullptr;
            o.alpha = fxaa && transparent ? alpha.data() : nullptr;
            tables.use(o);
            const size_t columns = size_t{ render::cpu::seam_count(tiles_x) } * channels * 9 * out_height;
            std::vector<float> seams(
                columns + (size_t{ render::cpu::seam_count(tiles_y) } * channels * 9 * out_width), 0.0f
            );
            o.seam_columns = seams.data();
            o.seam_rows = seams.data() + columns;
            for (uint32_t ty = 0; ty < tiles_y; ++ty)
            {
                for (uint32_t tx = 0; tx < tiles_x; ++tx)
                {
                    std::vector<float> planes(size_t{ render::cpu::TILE_PIXELS } * 4, 0.0f);
                    for (uint32_t y = 0; y < TILE; ++y)
                    {
                        for (uint32_t x = 0; x < TILE; ++x)
                        {
                            for (uint32_t c = 0; c < 4; ++c)
                            {
                                planes[(size_t{ c } * render::cpu::TILE_PIXELS) + (size_t{ y } * TILE) + x] =
                                    sample((tx * TILE) + x, (ty * TILE) + y, c);
                            }
                        }
                    }
                    constexpr size_t n = render::cpu::TILE_PIXELS;
                    const render::cpu::TileRadiance samples{ .r = planes.data(),
                                                             .g = planes.data() + n,
                                                             .b = planes.data() + (2 * n),
                                                             .tr = planes.data() + (3 * n) };
                    const render::cpu::TileJob tile{ .x = tx * TILE, .y = ty * TILE };
                    k.average_tile(f, tile, samples);
                }
            }
            for (uint32_t s = 0; s < render::cpu::seam_count(tiles_x); ++s)
            {
                k.average_seam(o, s, false);
            }
            for (uint32_t s = 0; s < render::cpu::seam_count(tiles_y); ++s)
            {
                k.average_seam(o, s, true);
            }
            for (uint32_t by = 0; by < out_height; ++by)
            {
                for (uint32_t bx = 0; bx < out_width; ++bx)
                {
                    std::array<float, 4> sums{};
                    for (uint32_t j = 0; j < factor; ++j)
                    {
                        for (uint32_t i = 0; i < factor; ++i)
                        {
                            for (uint32_t c = 0; c < channels; ++c)
                            {
                                sums.at(c) += sample((bx * factor) + i, (by * factor) + j, c);
                            }
                        }
                    }
                    const float scale = 1.0f / 9.0f;
                    std::array<float, 3> color = { sums[0] * scale, sums[1] * scale, sums[2] * scale };
                    int alpha_code = 255;
                    if (transparent)
                    {
                        const float mean = sums[3] * scale;
                        const bool visible = mean >= 1.0f / 255.0f;
                        for (size_t c = 0; c < 3; ++c)
                        {
                            color.at(c) = visible ? sums.at(c) / sums[3] : 0.0f;
                        }
                        alpha_code =
                            visible ? static_cast<int>(std::floor((std::clamp(mean, 0.0f, 1.0f) * 255.0f) + 0.5f)) : 0;
                    }
                    const size_t at = (size_t{ by } * out_width) + bx;
                    const std::string where = std::to_string(bx) + ", " + std::to_string(by);
                    if (fxaa)
                    {
                        std::array<float, 3> e{};
                        for (size_t c = 0; c < 3; ++c)
                        {
                            e.at(c) = shared(SharedFn::SrgbEncode, { std::clamp(color.at(c), 0.0f, 1.0f) });
                        }
                        if (encoded[at] != encoded_word(e[0], e[1], e[2]))
                        {
                            ASSERT_FAIL("encoded word at " + where);
                        }
                        if (transparent && alpha[at] != alpha_code)
                        {
                            ASSERT_FAIL("alpha at " + where);
                        }
                        continue;
                    }
                    for (size_t c = 0; c < 3; ++c)
                    {
                        if (image[(at * 4) + c] != code_of_display(color.at(c)))
                        {
                            ASSERT_FAIL("channel " + std::to_string(c) + " at " + where);
                        }
                    }
                    if (image[(at * 4) + 3] != alpha_code)
                    {
                        ASSERT_FAIL("alpha at " + where);
                    }
                }
            }
        }
    }
}

// A hard black and white image with edges at slopes 1 in 4 and 4 in 1 and a long straight edge,
// which no 1 in 4 staircase gives: the kernel's codes equal the reference's at every pixel, and
// the image takes every branch of the reference.
TEST(cpu_aa, fxaa_edge)
{
    constexpr uint32_t width = 70;
    constexpr uint32_t height = 50;
    std::vector<int32_t> plane(size_t{ width } * height);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const bool shallow = y >= 8 + (x / 4);
            const bool steep = x >= 46 + (y / 4);
            const bool white = y < 36 ? shallow != steep : y >= 40;
            plane[(size_t{ y } * width) + x] = white ? encoded_word(1.0f, 1.0f, 1.0f) : 0;
        }
    }
    const std::vector<uint8_t> image = fxaa_image(plane, width, height);
    const FxaaReference reference{ width, height, plane };
    bool early_exit = false;
    bool horizontal = false;
    bool vertical = false;
    bool pair_n = false;
    bool all_steps = false;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const FxaaReference::Result r = reference.at(static_cast<int32_t>(x), static_cast<int32_t>(y));
            early_exit |= !r.filtered;
            horizontal |= r.filtered && r.horizontal;
            vertical |= r.filtered && !r.horizontal;
            pair_n |= r.filtered && r.pair_n;
            all_steps |= r.all_steps;
            const uint8_t *got = image.data() + (((size_t{ y } * width) + x) * 4);
            for (size_t c = 0; c < 3; ++c)
            {
                if (got[c] != code_of_encoded(r.color.at(c)))
                {
                    ASSERT_FAIL(
                        "pixel " + std::to_string(x) + ", " + std::to_string(y) + " channel " + std::to_string(c) +
                        ": " + std::to_string(got[c]) + " against " + std::to_string(code_of_encoded(r.color.at(c)))
                    );
                }
            }
            ASSERT_EQ(static_cast<int>(got[3]), 255);
        }
    }
    ASSERT_TRUE(early_exit && horizontal && vertical && pair_n && all_steps);
}

// An edge whose luma range is under FXAA_EDGE_THRESHOLD_MIN keeps its codes; the colors sit at
// code centers, so the 11-bit store moves none.
TEST(cpu_aa, fxaa_dark)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    prep::PreparedScene scene = square_scene();
    // Code 64 against the background's 51: a luma range of 0.05.
    scene.materials[0] = unlit({ linear_of(64), linear_of(64), linear_of(64) });
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = square_frame(width, height, 1);
    f.look.background_colors = { vec3{ 0.2f, 0.2f, 0.2f }, vec3{ 0.2f, 0.2f, 0.2f } };
    const std::vector<uint8_t> plain = bytes_of(cpu->render(f));
    ASSERT_TRUE(std::ranges::count(plain, uint8_t{ 64 }) > 300);
    f.look.fxaa = true;
    ASSERT_TRUE(bytes_of(cpu->render(f)) == plain);
}

// Runs FXAA leaves alone take a shortcut to their 8-bit codes. A ramp one code a column keeps
// every run unfiltered, so at every level each 11-bit red and green code and each 10-bit blue code
// meets every noise value, and no noise, against the shared dither_code and unorm8_code.
TEST(cpu_aa, fxaa_unfiltered_codes)
{
    using render::cpu::NOISE_SIZE;
    constexpr uint32_t width = 2048;
    constexpr uint32_t height = NOISE_SIZE;
    constexpr size_t count = size_t{ width } * height;
    std::vector<int32_t> plane(count);
    std::vector<float> decoded(count * 3);
    for (size_t i = 0; i < count; ++i)
    {
        const auto x = static_cast<uint32_t>(i % width);
        const std::array<uint32_t, 3> codes = { x, 2047 - x, x / 2 };
        plane[i] = static_cast<int32_t>(codes[0] | (codes[1] << 11U) | (codes[2] << 22U));
        decoded[i] = static_cast<float>(codes[0]) / 2047.0f;
        decoded[count + i] = static_cast<float>(codes[1]) / 2047.0f;
        decoded[(count * 2) + i] = static_cast<float>(codes[2]) / 1023.0f;
    }
    std::vector<uint8_t> image(count * 4);
    std::vector<int32_t> noise(size_t{ NOISE_SIZE } * NOISE_SIZE);
    std::vector<float> noise_values(count * 3);
    std::vector<float> want(count * 3);
    render::cpu::Output o;
    o.width = width;
    o.height = height;
    o.pixels = image.data();
    o.stride = size_t{ width } * 4;
    o.encoded = plane.data();
    for (const render::cpu::Kernels *k : render::cpu::compiled_kernels())
    {
        if (!render::cpu::level_runs(k->level))
        {
            continue;
        }
        // Pass p gives the texel at column j and row y the value (j + y + 64 p) % 256, offset per
        // channel, so every column meets all 256 in each channel over the passes.
        for (int32_t pass = -1; pass < 4; ++pass)
        {
            o.noise = pass < 0 ? nullptr : noise.data();
            for (uint32_t y = 0; pass >= 0 && y < NOISE_SIZE; ++y)
            {
                for (uint32_t j = 0; j < NOISE_SIZE; ++j)
                {
                    const uint32_t v = (j + y + (64 * static_cast<uint32_t>(pass))) % 256;
                    noise[(size_t{ y } * NOISE_SIZE) + j] =
                        static_cast<int32_t>(v | (((v + 85) % 256) << 8U) | (((v + 170) % 256) << 16U));
                }
            }
            for (uint32_t y = 0; y < height; y += TILE)
            {
                for (uint32_t x = 0; x < width; x += TILE)
                {
                    k->fxaa_tile(o, x, y);
                }
            }
            render::cpu::SharedArrays arrays;
            arrays.count = count * 3;
            arrays.in[0] = decoded.data();
            arrays.out[0] = want.data();
            if (pass < 0)
            {
                k->shared_scalar(SharedFn::Unorm8Code, arrays);
            }
            else
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    for (size_t i = 0; i < count; ++i)
                    {
                        const auto texel =
                            static_cast<uint32_t>(noise[((i / width) * NOISE_SIZE) + ((i % width) % NOISE_SIZE)]);
                        noise_values[(c * count) + i] = static_cast<float>((texel >> (8 * c)) & 0xffU);
                    }
                }
                arrays.in[1] = noise_values.data();
                k->shared_scalar(SharedFn::DitherCode, arrays);
            }
            for (size_t i = 0; i < count; ++i)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    if (image[(i * 4) + c] != static_cast<uint8_t>(want[(c * count) + i]))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(k->level)) + ": pixel " + std::to_string(i) +
                            " channel " + std::to_string(c) + " pass " + std::to_string(pass) + " gives " +
                            std::to_string(image[(i * 4) + c]) + ", not " + std::to_string(want[(c * count) + i])
                        );
                    }
                }
                ASSERT_EQ(image[(i * 4) + 3], uint8_t{ 255 });
            }
        }
    }
}

// FXAA changes color only: with a transparent background, the alpha codes of a supersampled
// frame with FXAA equal those without.
TEST(cpu_aa, fxaa_alpha)
{
    const prep::PreparedScene scene = busy_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const uint32_t factor : { 1U, 2U, 3U })
    {
        frame::FrameDesc f = busy_frame(96, 64, factor);
        f.look.transparent_background = true;
        const std::vector<uint8_t> plain = bytes_of(cpu->render(f));
        f.look.fxaa = true;
        const std::vector<uint8_t> filtered = bytes_of(cpu->render(f));
        ASSERT_TRUE(cpu->render(f).has_alpha);
        size_t partial = 0;
        bool changed = false;
        for (size_t i = 0; i < plain.size(); i += 4)
        {
            ASSERT_EQ(filtered[i + 3], plain[i + 3]);
            if (plain[i + 3] != 0 && plain[i + 3] != 255)
            {
                ++partial;
            }
            changed |= std::memcmp(&plain[i], &filtered[i], 3) != 0;
        }
        ASSERT_TRUE(changed);
        ASSERT_TRUE(partial > 0);
    }
}

// A turned square at 1080p against its 16-sample truth: FXAA lowers the mean error of the edges.
TEST(cpu_aa, fxaa_quality)
{
    constexpr uint32_t width = 1920;
    constexpr uint32_t height = 1080;
    const prep::PreparedScene scene = square_scene();
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> truth = bytes_of(cpu->render(square_frame(width, height, 4)));
    frame::FrameDesc f = square_frame(width, height, 1);
    const std::vector<uint8_t> plain = bytes_of(cpu->render(f));
    f.look.fxaa = true;
    const std::vector<uint8_t> filtered = bytes_of(cpu->render(f));
    const auto mean_error = [&](const std::vector<uint8_t> &image)
    {
        double sum = 0.0;
        for (size_t i = 0; i < image.size(); ++i)
        {
            sum += i % 4 == 3 ? 0.0 : std::abs(static_cast<double>(image[i]) - static_cast<double>(truth[i]));
        }
        return sum / (static_cast<double>(width) * height * 3);
    };
    const double without = mean_error(plain);
    const double with = mean_error(filtered);
    std::printf("        mean error against 16 samples: %.4f without FXAA, %.4f with\n", without, with);
    ASSERT_TRUE(with < without);
}

// The backend takes factors 1 to 4 and renders at most its limit per axis; the app's fitting
// falls back to a smaller factor with its note when the render would exceed the limit or the
// budget.
TEST(cpu_aa, limits)
{
    const prep::PreparedScene scene = square_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const render::Limits limits = cpu->limits();
    ASSERT_EQ(limits.max_supersample, 4u);
    ASSERT_EQ(limits.max_dimension, 16384u);

    const auto wide = app::fit_supersample(4, 5000, 100, limits);
    ASSERT_TRUE(wide.has_value());
    ASSERT_EQ(wide->factor, 3u);
    ASSERT_FALSE(wide->reduced_by.empty());
    render::Limits tight = limits;
    tight.target_budget = uint64_t{ 400 } * 300 * limits.target_bytes_per_pixel;
    const auto budget = app::fit_supersample(4, 200, 150, tight);
    ASSERT_TRUE(budget.has_value());
    ASSERT_EQ(budget->factor, 2u);
    ASSERT_FALSE(budget->reduced_by.empty());

    frame::FrameDesc f = square_frame(40, 30, 4);
    const render::Image &image = cpu->render(f);
    ASSERT_EQ(image.width, 40u);
    ASSERT_EQ(image.height, 30u);
    ASSERT_EQ(static_cast<int>(image.row(15)[size_t{ 20 } * 4]), 255);
    for (const uint32_t factor : { 0U, 5U })
    {
        frame::FrameDesc bad = f;
        set_factor(bad, factor);
        bool threw = false;
        try
        {
            static_cast<void>(cpu->render(bad));
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }
    frame::FrameDesc large = square_frame(5000, 4, 4);
    bool threw = false;
    try
    {
        static_cast<void>(cpu->render(large));
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);
}

// Picks take output pixels and read the render sample at the center of the pixel's block: at
// factor 3 they name what a factor-1 render three times the size has at that sample.
TEST(cpu_aa, picks)
{
    constexpr uint32_t width = 41;
    constexpr uint32_t height = 29;
    const prep::PreparedScene scene = busy_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> small = cpu_backend(pool);
    const std::unique_ptr<render::Backend> large = cpu_backend(pool);
    upload(*small, scene);
    upload(*large, scene);
    frame::FrameDesc f = busy_frame(width, height, 3);
    f.look.fxaa = true;
    static_cast<void>(small->render(f));
    frame::FrameDesc big = busy_frame(width * 3, height * 3, 1);
    static_cast<void>(large->render(big));
    size_t hits = 0;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const std::optional<render::Hit> a = small->id_at(x, y);
            const std::optional<render::Hit> b = large->id_at((x * 3) + 1, (y * 3) + 1);
            ASSERT_EQ(a.has_value(), b.has_value());
            if (a)
            {
                ++hits;
                ASSERT_EQ(a->draw, b->draw);
                ASSERT_EQ(a->primitive, b->primitive);
            }
            ASSERT_EQ(small->depth_at(x, y), large->depth_at((x * 3) + 1, (y * 3) + 1));
        }
    }
    ASSERT_TRUE(hits > 200);
    ASSERT_FALSE(small->id_at(width, 0).has_value());
    ASSERT_FALSE(small->id_at(0, height).has_value());
}

// The FXAA planes exist only while frames run FXAA, and the seam planes only at factor 3.
TEST(cpu_aa, plane_freed)
{
    constexpr uint32_t size = 600;
    const prep::PreparedScene scene = square_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = square_frame(size, size, 1);
    f.look.transparent_background = true;
    f.look.fxaa = true;
    static_cast<void>(cpu->render(f));
    const std::optional<size_t> held = heap_bytes();
    f.look.fxaa = false;
    static_cast<void>(cpu->render(f));
    const std::optional<size_t> freed = heap_bytes();
    if (held && freed)
    {
        // The encoded and alpha planes: 5 bytes per output pixel.
        ASSERT_TRUE(*held >= *freed + (size_t{ size } * size * 5));
    }

    set_factor(f, 3);
    static_cast<void>(cpu->render(f));
    const std::optional<size_t> seamed = heap_bytes();
    set_factor(f, 2);
    static_cast<void>(cpu->render(f));
    const std::optional<size_t> unseamed = heap_bytes();
    if (seamed && unseamed)
    {
        // 38 seam columns and 38 seam rows of 600 blocks of 9 samples of 4 floats; the check
        // counts 36 of them.
        ASSERT_TRUE(*seamed >= *unseamed + (size_t{ 36 } * 9 * 4 * 4 * size));
    }
}

// The busy scene at factor 3 with FXAA at 1, 3 and 16 threads, and at the baseline level within
// the last bits of the shared math.
TEST(cpu_aa, threads_and_levels)
{
    const prep::PreparedScene scene = busy_scene();
    frame::FrameDesc f = busy_frame(211, 137, 3);
    f.look.fxaa = true;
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
    ASSERT_TRUE(worst_difference(bytes_of(baseline->render(f)), reference) <= 1);
}
