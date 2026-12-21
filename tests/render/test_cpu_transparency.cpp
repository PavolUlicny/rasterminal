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
#include "src/render/backdrop.h"
#include "src/render/backend.h"
#include "src/render/cpu/cpu_backend.h"
#include "src/render/cpu/front_end.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "tests/parity/image_diff.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/render/refraction_cases.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The host references are double and need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

// Sanitizer runtimes define the global operator new and delete themselves, and Clang links them
// statically, where the counting replacements would be second definitions.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define RASTERMINAL_COUNTS_ALLOCATIONS 0
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer) || __has_feature(memory_sanitizer)
#define RASTERMINAL_COUNTS_ALLOCATIONS 0
#endif
#endif
#ifndef RASTERMINAL_COUNTS_ALLOCATIONS
#define RASTERMINAL_COUNTS_ALLOCATIONS 1
#endif

#if RASTERMINAL_COUNTS_ALLOCATIONS
namespace
{
    // Allocations through the global operator new while counting() is set, for the steady-state
    // test, and the bytes allocated and not yet freed. Every unaligned form is replaced, so each
    // pairs with a delete that frees it here; aligned allocations go to the library's own operators
    // and are not counted.
    std::atomic<bool> &counting() noexcept
    {
        static std::atomic<bool> on{ false };
        return on;
    }

    std::atomic<size_t> &allocations() noexcept
    {
        static std::atomic<size_t> count{ 0 };
        return count;
    }

    std::atomic<size_t> &live_bytes() noexcept
    {
        static std::atomic<size_t> bytes{ 0 };
        return bytes;
    }

    // Each block starts with its size, in a header as large as malloc's alignment so the caller's
    // part keeps it.
    constexpr size_t HEADER = alignof(std::max_align_t);

    void *counted(std::size_t size) noexcept
    {
        if (counting().load(std::memory_order_relaxed))
        {
            allocations().fetch_add(1, std::memory_order_relaxed);
        }
        if (size > SIZE_MAX - HEADER)
        {
            return nullptr;
        }
        void *block = std::malloc(HEADER + size); // NOLINT(cppcoreguidelines-no-malloc,hicpp-no-malloc)
        if (block == nullptr)
        {
            return nullptr;
        }
        std::memcpy(block, &size, sizeof(size));
        live_bytes().fetch_add(size, std::memory_order_relaxed);
        return static_cast<unsigned char *>(block) + HEADER;
    }

    void *counted_or_throw(std::size_t size)
    {
        void *p = counted(size);
        if (p == nullptr)
        {
            throw std::bad_alloc();
        }
        return p;
    }

    void release(void *p) noexcept
    {
        if (p == nullptr)
        {
            return;
        }
        void *block = static_cast<unsigned char *>(p) - HEADER;
        size_t size = 0;
        std::memcpy(&size, block, sizeof(size));
        live_bytes().fetch_sub(size, std::memory_order_relaxed);
        std::free(block); // NOLINT(cppcoreguidelines-no-malloc,hicpp-no-malloc)
    }
} // namespace

void *operator new(std::size_t size)
{
    return counted_or_throw(size);
}

void *operator new[](std::size_t size)
{
    return counted_or_throw(size);
}

void *operator new(std::size_t size, const std::nothrow_t & /*tag*/) noexcept
{
    return counted(size);
}

void *operator new[](std::size_t size, const std::nothrow_t & /*tag*/) noexcept
{
    return counted(size);
}

void operator delete(void *p) noexcept
{
    release(p);
}

void operator delete[](void *p) noexcept
{
    release(p);
}

void operator delete(void *p, std::size_t /*size*/) noexcept
{
    release(p);
}

void operator delete[](void *p, std::size_t /*size*/) noexcept
{
    release(p);
}

void operator delete(void *p, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}

void operator delete[](void *p, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}
#endif

namespace
{
    namespace ref = shared_math_cases::reference;
    using DVec = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;
    using prep::BlendMode;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;

    double dbl(float f)
    {
        return static_cast<double>(f);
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

    // Each channel within one code of the display value `want`, with an opaque alpha.
    void expect_display(const Pixel &got, const DVec &want, const std::string &where)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int expected = code_of(want.at(c));
            if (std::abs(static_cast<int>(got.at(c)) - expected) > 1)
            {
                ASSERT_FAIL(
                    where + " channel " + std::to_string(c) + ": " + std::to_string(got.at(c)) +
                    " != " + std::to_string(expected)
                );
            }
        }
        ASSERT_EQ(got[3], uint8_t{ 255 });
    }

    // The eye at the origin looking down -Z, a black background, no tone mapping, no lights and
    // no environment.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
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
        v.render_width = width;
        v.render_height = height;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    // The same frame over a white background, whose display value is 1: a pixel's display
    // value there is L + T, against L over black.
    frame::FrameDesc on_white(frame::FrameDesc f)
    {
        f.look.background_colors = { vec3{ 1.0f, 1.0f, 1.0f }, vec3{ 1.0f, 1.0f, 1.0f } };
        return f;
    }

    frame::InstanceTransform identity()
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        return t;
    }

    // A turn by `radians` about the view axis through (cx, cy) at depth -z.
    frame::InstanceTransform turned(float radians, float cx, float cy)
    {
        const float c = std::cos(radians);
        const float s = std::sin(radians);
        frame::InstanceTransform t;
        t.rows = { vec4{ c, -s, 0.0f, cx - (c * cx) + (s * cy) }, vec4{ s, c, 0.0f, cy - (s * cx) - (c * cy) },
                   vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        return t;
    }

    void add_instance(frame::FrameDesc &f, const frame::InstanceTransform &transform)
    {
        f.instances.push_back(transform);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // One draw of `mesh` over instance `instance`, which the frame must have.
    void add_draw_of(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        uint32_t instance,
        frame::DrawClass draw_class = frame::DrawClass::Blend
    )
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = instance;
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
    }

    // add_draw_of over a new identity instance.
    void add_draw(frame::FrameDesc &f, uint32_t mesh, uint32_t material, frame::DrawClass draw_class)
    {
        add_instance(f, identity());
        add_draw_of(f, mesh, material, static_cast<uint32_t>(f.instances.size() - 1), draw_class);
    }

    // The camera-relative point of the eye ray through render position (x, y), in pixels from
    // the top-left corner, at distance `depth` along -Z.
    vec3 at_pixel(uint32_t width, uint32_t height, double x, double y, double depth)
    {
        const double t = std::tan(static_cast<double>(YFOV) * 0.5);
        const double aspect = static_cast<double>(width) / height;
        return { static_cast<float>(((2.0 * x / width) - 1.0) * t * aspect * depth),
                 static_cast<float>((1.0 - (2.0 * y / height)) * t * depth), static_cast<float>(-depth) };
    }

    // A rectangle facing the eye at `depth` whose corners lie on the pixel corners (x0, y0) and
    // (x1, y1), so it covers the pixel centers of columns [x0, x1) and rows [y0, y1).
    prep::PreparedPrimitive
    rect(uint32_t width, uint32_t height, double x0, double y0, double x1, double y1, double depth)
    {
        prep::PreparedPrimitive p;
        p.positions = { at_pixel(width, height, x0, y1, depth), at_pixel(width, height, x1, y1, depth),
                        at_pixel(width, height, x1, y0, depth), at_pixel(width, height, x0, y0, depth) };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // An opaque surface of radiance `emissive` in a scene without lights.
    prep::Material glow(vec3 emissive)
    {
        prep::Material m;
        m.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
        m.roughness = 1.0f;
        m.emissive = emissive;
        return m;
    }

    // A blend-class material whose fragments have straight color `color` (unlit, so the color
    // is the radiance and the base color both) and opacity `alpha`.
    prep::Material glass(vec3 color, float alpha, BlendMode mode)
    {
        prep::Material m;
        m.base_color = { color.x, color.y, color.z, alpha };
        m.unlit = true;
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = mode;
        return m;
    }

    struct Layer
    {
        DVec color;
        double alpha = 0.0;
        BlendMode mode = BlendMode::Blend;
        DVec weight{}; // Transmission: the background's weight through the surface
    };

    Layer layer_of(const prep::Material &m)
    {
        return { { dbl(m.base_color.x), dbl(m.base_color.y), dbl(m.base_color.z) }, dbl(m.base_color.w), m.blend_mode };
    }

    // The backends' front-to-back recurrences over `layers`, nearest first, in front of L and T.
    void composite(const std::vector<Layer> &layers, DVec &l, DVec &t)
    {
        DVec lf{};
        DVec tf = { 1.0, 1.0, 1.0 };
        for (const Layer &layer : layers)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                switch (layer.mode)
                {
                case BlendMode::Blend:
                    lf.at(c) += tf.at(c) * layer.alpha * layer.color.at(c);
                    tf.at(c) *= 1.0 - layer.alpha;
                    break;
                case BlendMode::Additive:
                    lf.at(c) += tf.at(c) * layer.alpha * layer.color.at(c);
                    break;
                case BlendMode::Multiply:
                    tf.at(c) *= 1.0 + (layer.alpha * (layer.color.at(c) - 1.0));
                    break;
                case BlendMode::Transmission:
                    lf.at(c) += tf.at(c) * layer.alpha * layer.color.at(c);
                    tf.at(c) *= 1.0 - layer.alpha + (layer.alpha * layer.weight.at(c));
                    break;
                }
            }
        }
        for (size_t c = 0; c < 3; ++c)
        {
            l.at(c) = lf.at(c) + (tf.at(c) * l.at(c));
            t.at(c) = tf.at(c) * t.at(c);
        }
    }

    // The display values of `layers` over an opaque surface of radiance `behind`, and over
    // nothing on black and on white backgrounds, with no tone mapping.
    struct Expected
    {
        DVec over_opaque;
        DVec on_black;
        DVec on_white;
    };

    Expected expected(const std::vector<Layer> &layers, const DVec &behind)
    {
        Expected e{};
        DVec l = behind;
        DVec t{};
        composite(layers, l, t);
        e.over_opaque = l;
        l = {};
        t = { 1.0, 1.0, 1.0 };
        composite(layers, l, t);
        e.on_black = l;
        for (size_t c = 0; c < 3; ++c)
        {
            e.on_white.at(c) = l.at(c) + t.at(c);
        }
        return e;
    }

    // Every transparent fragment the CPU raster keeps, per render pixel, from the front end,
    // raster_tile and raster_blend_tile of one level.
    struct FragmentLists
    {
        uint32_t width = 0;
        std::vector<std::vector<render::cpu::Fragment>> at;
        size_t compact_entries = 0; // compact records among the blend bins

        [[nodiscard]] const std::vector<render::cpu::Fragment> &of(uint32_t x, uint32_t y) const
        {
            return at.at((size_t{ y } * width) + x);
        }
        [[nodiscard]] size_t total() const
        {
            size_t n = 0;
            for (const std::vector<render::cpu::Fragment> &list : at)
            {
                n += list.size();
            }
            return n;
        }
    };

    FragmentLists fragments_of(
        const prep::PreparedScene &scene,
        const frame::FrameDesc &f,
        const render::cpu::Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        using render::cpu::TILE_PIXELS;
        using render::cpu::TILE_SIZE;
        const uint32_t width = f.view.output_width;
        const uint32_t height = f.view.output_height;
        render::cpu::FrontEnd front;
        front.run(f, &scene, width, height, kernels, pool);
        FragmentLists out;
        out.width = width;
        out.at.resize(size_t{ width } * height);
        std::vector<float> depth(TILE_PIXELS);
        std::vector<uint32_t> instance(TILE_PIXELS);
        std::vector<uint32_t> primitive(TILE_PIXELS);
        std::vector<render::cpu::Fragment> storage;
        std::vector<uint32_t> order;
        const std::vector<render::cpu::BinChunk> &chunks = front.chunks();
        const std::vector<render::cpu::BinChunk> &blend = front.blend_chunks();
        const size_t tiles = size_t{ front.tiles_x() } * front.tiles_y();
        for (size_t t = 0; t < tiles; ++t)
        {
            const render::cpu::TileJob job{ .chunks = chunks.data(),
                                            .chunk_count = chunks.size(),
                                            .blend_chunks = blend.data(),
                                            .blend_chunk_count = blend.size(),
                                            .tile = static_cast<uint32_t>(t),
                                            .x = static_cast<uint32_t>(t % front.tiles_x()) * TILE_SIZE,
                                            .y = static_cast<uint32_t>(t / front.tiles_x()) * TILE_SIZE,
                                            .depth = depth.data(),
                                            .instance = instance.data(),
                                            .primitive = primitive.data() };
            kernels.raster_tile(job);
            render::cpu::FragmentArena arena{ storage.data(), order.data(), storage.size(), 0 };
            kernels.raster_blend_tile(job, arena);
            if (arena.count > arena.capacity)
            {
                storage.resize(arena.count);
                order.resize(arena.count);
                arena = { storage.data(), order.data(), storage.size(), 0 };
                kernels.raster_blend_tile(job, arena);
            }
            for (size_t i = 0; i < arena.count; ++i)
            {
                const render::cpu::Fragment &fragment = storage[i];
                const uint32_t x = job.x + (fragment.pixel % TILE_SIZE);
                const uint32_t y = job.y + (fragment.pixel / TILE_SIZE);
                ASSERT_TRUE(x < width && y < height);
                out.at[(size_t{ y } * width) + x].push_back(fragment);
            }
        }
        for (const render::cpu::BinChunk &chunk : blend)
        {
            for (uint32_t e = 0; e < chunk.tile_start[tiles]; ++e)
            {
                out.compact_entries += (chunk.entries[e] & render::cpu::COMPACT_ENTRY) != 0 ? 1U : 0U;
            }
        }
        return out;
    }

    std::vector<const render::cpu::Kernels *> runnable_kernels()
    {
        std::vector<const render::cpu::Kernels *> out;
        for (const render::cpu::Kernels *k : render::cpu::compiled_kernels())
        {
            if (render::cpu::level_runs(k->level))
            {
                out.push_back(k);
            }
        }
        return out;
    }

    bool has_pass(const render::FrameStats &stats, const std::string &name)
    {
        return std::ranges::any_of(stats.passes, [&name](const render::PassTime &p) { return p.pass == name; });
    }

    // The scene of the blend-mode and order tests: an opaque surface of radiance BEHIND over the
    // left half of a 64 by 48 view at depth 6, mesh 0 with material 0, and glass rectangles over
    // the middle at depths 2, 3 and 4, meshes 1 to 3 with materials 1 to 3.
    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;
    constexpr vec3 BEHIND = { 0.2f, 0.4f, 0.6f };

    prep::PreparedScene layered_scene(const std::array<prep::Material, 3> &glasses)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 0, 0, WIDTH / 2.0, HEIGHT, 6.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 56, 40, 2.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 4, 12, 60, 36, 3.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 12, 4, 52, 44, 4.0)));
        scene.materials = { glow(BEHIND), glasses[0], glasses[1], glasses[2] };
        return scene;
    }

    std::array<prep::Material, 3> layered_glasses()
    {
        return { glass({ 0.9f, 0.5f, 0.2f }, 0.6f, BlendMode::Blend),
                 glass({ 0.1f, 0.3f, 0.2f }, 0.8f, BlendMode::Additive),
                 glass({ 0.3f, 0.9f, 0.6f }, 0.7f, BlendMode::Multiply) };
    }

    // The layered scene's opaque surface, then its glasses in the order `order` names them.
    frame::FrameDesc layered_frame(const std::array<uint32_t, 3> &order)
    {
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        for (const uint32_t g : order)
        {
            add_draw(f, 1 + g, 1 + g, frame::DrawClass::Blend);
        }
        return f;
    }
} // namespace

// A blend quad wholly behind an opaque one leaves no fragment in any tile, and the image is the
// opaque-only frame's.
TEST(cpu_transparency, behind_opaque)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 0, 0, WIDTH, HEIGHT, 3.0)));
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 4, 4, 60, 44, 5.0)));
    scene.materials = { glow(BEHIND), glass({ 1.0f, 1.0f, 1.0f }, 0.5f, BlendMode::Blend) };
    frame::FrameDesc opaque = frame_of(WIDTH, HEIGHT);
    add_draw(opaque, 0, 0, frame::DrawClass::Opaque);
    frame::FrameDesc both = opaque;
    add_draw(both, 1, 1, frame::DrawClass::Blend);

    platform::ThreadPool pool(4);
    for (const render::cpu::Kernels *k : runnable_kernels())
    {
        ASSERT_EQ(fragments_of(scene, both, *k, pool).total(), size_t{ 0 });
    }
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> alone = bytes_of(cpu->render(opaque));
    ASSERT_TRUE(bytes_of(cpu->render(both)) == alone);
}

// One fragment of each mode over a known opaque radiance and over nothing: L and T against the
// recurrences in double, read as the display value over black (L) and over white (L + T).
TEST(cpu_transparency, blend_modes)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    for (const BlendMode mode : { BlendMode::Blend, BlendMode::Additive, BlendMode::Multiply })
    {
        const prep::Material g = glass({ 0.9f, 0.5f, 0.2f }, 0.6f, mode);
        prep::PreparedScene scene = layered_scene({ g, g, g });
        upload(*cpu, scene);
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        const std::vector<uint8_t> black = bytes_of(cpu->render(f));
        const render::Image &white = cpu->render(on_white(f));
        ASSERT_TRUE(has_pass(cpu->stats(), "transparency"));
        const Expected e = expected({ layer_of(g) }, { dbl(BEHIND.x), dbl(BEHIND.y), dbl(BEHIND.z) });
        const std::string where = "mode " + std::to_string(static_cast<int>(mode));
        const auto black_at = [&black](uint32_t x, uint32_t y)
        {
            const size_t at = ((size_t{ y } * WIDTH) + x) * 4;
            return Pixel{ black[at], black[at + 1], black[at + 2], black[at + 3] };
        };
        expect_display(black_at(16, 24), e.over_opaque, where + " over the opaque surface");
        expect_display(pixel(white, 16, 24), e.over_opaque, where + " over the opaque surface, white");
        expect_display(black_at(48, 24), e.on_black, where + " over black");
        expect_display(pixel(white, 48, 24), e.on_white, where + " over white");
        expect_display(black_at(60, 24), { 0.0, 0.0, 0.0 }, where + " beside the glass");
        expect_display(pixel(white, 60, 24), { 1.0, 1.0, 1.0 }, where + " beside the glass, white");
    }
}

// Three overlapping blend, additive and multiply quads at different depths, submitted in every
// order: identical images, which match the recurrences nearest first.
TEST(cpu_transparency, order)
{
    const prep::PreparedScene scene = layered_scene(layered_glasses());
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    std::array<uint32_t, 3> order = { 0, 1, 2 };
    const std::vector<uint8_t> first = bytes_of(cpu->render(layered_frame(order)));
    const render::Image &white = cpu->render(on_white(layered_frame(order)));
    const std::array<prep::Material, 3> glasses = layered_glasses();
    const std::vector<Layer> layers = { layer_of(glasses[0]), layer_of(glasses[1]), layer_of(glasses[2]) };
    const Expected e = expected(layers, { dbl(BEHIND.x), dbl(BEHIND.y), dbl(BEHIND.z) });
    expect_display(pixel(white, 20, 24), e.over_opaque, "three layers over the opaque surface");
    expect_display(pixel(white, 44, 24), e.on_white, "three layers over white");
    const size_t at = ((size_t{ 24 } * WIDTH) + 44) * 4;
    expect_display({ first[at], first[at + 1], first[at + 2], first[at + 3] }, e.on_black, "three layers over black");
    while (std::ranges::next_permutation(order).found)
    {
        ASSERT_TRUE(bytes_of(cpu->render(layered_frame(order))) == first);
    }
}

// Coplanar fragments composite by the lower draw-instance index first, whatever the order of the
// draws, then by the lower primitive index.
TEST(cpu_transparency, ties)
{
    constexpr uint32_t width = 48;
    constexpr uint32_t height = 32;
    const prep::Material red = glass({ 1.0f, 0.0f, 0.0f }, 0.5f, BlendMode::Blend);
    const prep::Material green = glass({ 0.0f, 1.0f, 0.0f }, 0.5f, BlendMode::Blend);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(width, height, 4, 4, 44, 28, 3.0)));
    // Two triangles on the same three points, the first red and the second green by vertex color.
    prep::PreparedPrimitive twice;
    const std::array<vec3, 3> corners = { at_pixel(width, height, -40, 80, 3.0), at_pixel(width, height, 90, 80, 3.0),
                                          at_pixel(width, height, 24, -60, 3.0) };
    for (size_t copy = 0; copy < 2; ++copy)
    {
        for (const vec3 &c : corners)
        {
            twice.positions.push_back(c);
            twice.normals.emplace_back(0.0f, 0.0f, 1.0f);
            twice.colors.push_back(
                copy == 0 ? prep::Color16{ 65535, 0, 0, 65535 } : prep::Color16{ 0, 65535, 0, 65535 }
            );
        }
    }
    twice.indices = { 0, 1, 2, 3, 4, 5 };
    scene.meshes.push_back(mesh_of(twice));
    prep::PreparedPrimitive swapped = twice;
    swapped.indices = { 3, 4, 5, 0, 1, 2 };
    scene.meshes.push_back(mesh_of(swapped));
    scene.materials = { red, green, glass({ 1.0f, 1.0f, 1.0f }, 0.5f, BlendMode::Blend) };

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    // Instance 0 is red and instance 1 green, or the other way round; each pair of draws goes
    // in both orders.
    const DVec red_first = { 0.5, 0.25, 0.0 };
    const DVec green_first = { 0.25, 0.5, 0.0 };
    for (const bool red_is_first_instance : { true, false })
    {
        std::vector<uint8_t> image;
        for (const bool red_drawn_first : { true, false })
        {
            frame::FrameDesc f = frame_of(width, height);
            add_instance(f, identity());
            add_instance(f, identity());
            const uint32_t red_instance = red_is_first_instance ? 0 : 1;
            if (red_drawn_first)
            {
                add_draw_of(f, 0, 0, red_instance);
                add_draw_of(f, 0, 1, 1 - red_instance);
            }
            else
            {
                add_draw_of(f, 0, 1, 1 - red_instance);
                add_draw_of(f, 0, 0, red_instance);
            }
            const render::Image &rendered = cpu->render(f);
            expect_display(pixel(rendered, 24, 16), red_is_first_instance ? red_first : green_first, "instances");
            if (image.empty())
            {
                image = bytes_of(rendered);
            }
            ASSERT_TRUE(bytes_of(rendered) == image);
        }
    }
    for (const uint32_t mesh : { 1U, 2U })
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, mesh, 2, frame::DrawClass::Blend);
        expect_display(pixel(cpu->render(f), 24, 16), mesh == 1 ? red_first : green_first, "primitives");
    }
}

// 100 layers at one pixel, submitted out of depth order and mixing the three modes, against the
// double recurrence: every fragment counts.
TEST(cpu_transparency, deep_pixel)
{
    constexpr uint32_t width = 40;
    constexpr uint32_t height = 40;
    constexpr uint32_t layers = 100;
    prep::PreparedScene scene;
    std::vector<Layer> nearest_first;
    for (uint32_t i = 0; i < layers; ++i)
    {
        // Layer i lies at depth 2 + i / 50, so index order is nearest first.
        scene.meshes.push_back(mesh_of(rect(width, height, 10, 10, 30, 30, 2.0 + (i * 0.02))));
        const auto mode = static_cast<BlendMode>(i % 3);
        const float k = static_cast<float>(i) / static_cast<float>(layers);
        const vec3 color = mode == BlendMode::Multiply ? vec3{ 0.98f - (0.05f * k), 0.97f, 0.99f - (0.02f * k) }
                                                       : vec3{ 0.2f + (0.6f * k), 0.5f, 0.8f - (0.5f * k) };
        const float alpha = mode == BlendMode::Additive ? 0.02f : 0.05f + (0.1f * k);
        scene.materials.push_back(glass(color, alpha, mode));
        nearest_first.push_back(layer_of(scene.materials.back()));
    }
    frame::FrameDesc f = frame_of(width, height);
    for (uint32_t s = 0; s < layers; ++s)
    {
        const uint32_t i = (s * 37) % layers;
        add_draw(f, i, i, frame::DrawClass::Blend);
    }
    platform::ThreadPool pool(4);
    for (const render::cpu::Kernels *k : runnable_kernels())
    {
        ASSERT_EQ(fragments_of(scene, f, *k, pool).of(20, 20).size(), size_t{ layers });
    }
    const Expected e = expected(nearest_first, {});
    for (const render::CpuIsa isa : { render::CpuIsa::Best, render::CpuIsa::Baseline })
    {
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool, isa);
        upload(*cpu, scene);
        expect_display(pixel(cpu->render(f), 20, 20), e.on_black, "deep pixel over black");
        expect_display(pixel(cpu->render(on_white(f)), 20, 20), e.on_white, "deep pixel over white");
    }
}

// Six full-frame layers give each tile row 192 fragments. A cap of 768 makes every tile composite
// in bands of 4 rows, halving from the whole tile, and the image equals the uncapped one; the
// partial bottom tiles take bands past the frame. A cap of 100 truncates every row.
TEST(cpu_transparency, bands)
{
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 40;
    constexpr uint32_t layers = 6;
    prep::PreparedScene scene;
    frame::FrameDesc f = frame_of(width, height);
    for (uint32_t i = 0; i < layers; ++i)
    {
        scene.meshes.push_back(mesh_of(rect(width, height, 0, 0, width, height, 2.0 + (i * 0.1))));
        const auto mode = static_cast<BlendMode>(i % 3);
        scene.materials.push_back(glass({ 0.3f + (0.1f * static_cast<float>(i)), 0.6f, 0.9f }, 0.4f, mode));
        add_draw(f, i, i, frame::DrawClass::Blend);
    }
    constexpr uint64_t fragment_bytes = sizeof(render::cpu::Fragment) + sizeof(uint32_t);
    platform::ThreadPool pool(4);
    for (const render::CpuIsa isa : { render::CpuIsa::Best, render::CpuIsa::Baseline })
    {
        const auto capped = [&pool, &scene, isa](uint64_t fragments)
        {
            platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
                render::cpu::create_cpu_backend(pool, render::CpuOptions{ .isa = isa }, fragments * fragment_bytes);
            if (!made)
            {
                ASSERT_FAIL(made.error());
            }
            upload(**made, scene);
            return std::move(*made);
        };
        const std::unique_ptr<render::Backend> whole = cpu_backend(pool, isa);
        upload(*whole, scene);
        const std::vector<uint8_t> want = bytes_of(whole->render(f));
        ASSERT_FALSE(whole->stats().truncated);

        const std::unique_ptr<render::Backend> banded = capped(768);
        for (int frame = 0; frame < 2; ++frame)
        {
            ASSERT_TRUE(bytes_of(banded->render(f)) == want);
            ASSERT_FALSE(banded->stats().truncated);
        }
        const std::unique_ptr<render::Backend> truncated = capped(100);
        static_cast<void>(truncated->render(f));
        ASSERT_TRUE(truncated->stats().truncated);
    }
}

// A turned blend quad across tile corners: every pixel the opaque raster covers with it holds
// exactly one fragment and no other pixel holds any, and its color does not change at the seams.
TEST(cpu_transparency, tile_seams)
{
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 96;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(width, height, 18, 22, 78, 74, 3.0)));
    scene.materials = { glass({ 0.4f, 0.7f, 0.9f }, 0.5f, BlendMode::Blend) };
    const vec3 center = at_pixel(width, height, 48.0, 48.0, 3.0);
    frame::FrameDesc blend = frame_of(width, height);
    add_instance(blend, turned(0.4f, center.x, center.y));
    add_draw_of(blend, 0, 0, 0);
    frame::FrameDesc opaque = blend;
    opaque.draws[0].draw_class = frame::DrawClass::Opaque;

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    static_cast<void>(cpu->render(opaque));
    std::vector<bool> covered(size_t{ width } * height);
    size_t inside = 0;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            covered[(size_t{ y } * width) + x] = cpu->id_at(x, y).has_value();
            inside += cpu->id_at(x, y).has_value() ? 1U : 0U;
        }
    }
    ASSERT_TRUE(inside > 2000);
    for (const render::cpu::Kernels *k : runnable_kernels())
    {
        const FragmentLists lists = fragments_of(scene, blend, *k, pool);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                ASSERT_EQ(lists.of(x, y).size(), covered[(size_t{ y } * width) + x] ? size_t{ 1 } : size_t{ 0 });
            }
        }
    }
    const render::Image &image = cpu->render(blend);
    const Pixel inner = pixel(image, 48, 48);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            ASSERT_TRUE(pixel(image, x, y) == (covered[(size_t{ y } * width) + x] ? inner : Pixel{ 0, 0, 0, 255 }));
        }
    }
}

// A blend triangle whose bounds hold one pixel center becomes a compact record and still leaves
// its fragment.
TEST(cpu_transparency, compact)
{
    prep::PreparedScene scene;
    prep::PreparedPrimitive speck;
    speck.positions = { at_pixel(WIDTH, HEIGHT, 37.2, 21.8, 3.0), at_pixel(WIDTH, HEIGHT, 37.9, 21.7, 3.0),
                        at_pixel(WIDTH, HEIGHT, 37.4, 21.1, 3.0) };
    speck.normals.assign(3, vec3{ 0.0f, 0.0f, 1.0f });
    speck.indices = { 0, 1, 2 };
    scene.meshes.push_back(mesh_of(speck));
    const prep::Material g = glass({ 0.9f, 0.6f, 0.3f }, 0.7f, BlendMode::Blend);
    scene.materials = { g };
    frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
    add_draw(f, 0, 0, frame::DrawClass::Blend);

    platform::ThreadPool pool(4);
    for (const render::cpu::Kernels *k : runnable_kernels())
    {
        const FragmentLists lists = fragments_of(scene, f, *k, pool);
        ASSERT_EQ(lists.compact_entries, size_t{ 1 });
        ASSERT_EQ(lists.total(), size_t{ 1 });
        ASSERT_EQ(lists.of(37, 21).size(), size_t{ 1 });
    }
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const Expected e = expected({ layer_of(g) }, {});
    expect_display(pixel(cpu->render(f), 37, 21), e.on_black, "compact fragment");
}

// Multiply glass over a colored background tints each channel by its own transmittance.
TEST(cpu_transparency, transmittance)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 56, 40, 3.0)));
    scene.materials = { glass({ 0.9f, 0.4f, 0.1f }, 1.0f, BlendMode::Multiply),
                        glass({ 0.9f, 0.4f, 0.1f }, 0.5f, BlendMode::Multiply) };
    const vec3 srgb = { 0.8f, 0.7f, 0.6f };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (uint32_t m = 0; m < 2; ++m)
    {
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        f.look.background_colors = { srgb, srgb };
        add_draw(f, 0, m, frame::DrawClass::Blend);
        const render::Image &image = cpu->render(f);
        const DVec back = { ref::srgb_decode(dbl(srgb.x)), ref::srgb_decode(dbl(srgb.y)),
                            ref::srgb_decode(dbl(srgb.z)) };
        DVec l{};
        DVec t = { 1.0, 1.0, 1.0 };
        composite({ layer_of(scene.materials[m]) }, l, t);
        expect_display(pixel(image, 32, 24), { t[0] * back[0], t[1] * back[1], t[2] * back[2] }, "tinted background");
        expect_display(pixel(image, 2, 2), back, "background");
    }
}

// With a transparent background, alpha is max(1 - mean(T), max(P)) over glass: from gray T for
// blend glass and from per-channel T for multiply glass.
TEST(cpu_transparency, transparent_background)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 56, 40, 3.0)));
    scene.materials = { glass({ 0.2f, 0.6f, 0.9f }, 0.4f, BlendMode::Blend),
                        glass({ 0.2f, 0.5f, 0.8f }, 1.0f, BlendMode::Multiply) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (uint32_t m = 0; m < 2; ++m)
    {
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        f.look.transparent_background = true;
        add_draw(f, 0, m, frame::DrawClass::Blend);
        const render::Image &image = cpu->render(f);
        ASSERT_TRUE(image.has_alpha);
        DVec l{};
        DVec t = { 1.0, 1.0, 1.0 };
        composite({ layer_of(scene.materials[m]) }, l, t);
        const double alpha = std::max({ 1.0 - ((t[0] + t[1] + t[2]) / 3.0), l[0], l[1], l[2] });
        const Pixel got = pixel(image, 32, 24);
        const std::string where = "material " + std::to_string(m);
        ASSERT_TRUE(std::abs(static_cast<int>(got[3]) - static_cast<int>(std::floor((alpha * 255.0) + 0.5))) <= 1);
        for (size_t c = 0; c < 3; ++c)
        {
            if (std::abs(static_cast<int>(got.at(c)) - code_of(l.at(c) / alpha)) > 1)
            {
                ASSERT_FAIL(where + " channel " + std::to_string(c) + ": " + std::to_string(got.at(c)));
            }
        }
        ASSERT_TRUE(pixel(image, 2, 2) == (Pixel{ 0, 0, 0, 0 }));
    }
}

// Transparent fragments write no ids or depth: a pixel under glass reports the opaque surface
// behind it, and one under glass alone reports nothing.
TEST(cpu_transparency, id_at)
{
    const prep::PreparedScene scene = layered_scene(layered_glasses());
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const frame::FrameDesc f = layered_frame({ 0, 1, 2 });
    static_cast<void>(cpu->render(f));
    const std::optional<render::Hit> hit = cpu->id_at(16, 24);
    ASSERT_TRUE(hit.has_value());
    ASSERT_EQ(hit->draw, uint32_t{ 0 });
    ASSERT_EQ(hit->material, uint32_t{ 0 });
    const vec3 p = at_pixel(WIDTH, HEIGHT, 16.5, 24.5, 6.0);
    const double distance = std::sqrt(dbl((p.x * p.x) + (p.y * p.y) + (p.z * p.z)));
    ASSERT_TRUE(std::abs(dbl(cpu->depth_at(16, 24)) - distance) < 1e-3 * distance);
    ASSERT_TRUE(!cpu->id_at(48, 24).has_value());
    ASSERT_TRUE(std::isinf(cpu->depth_at(48, 24)));
}

// A frame without blend draws has no transparency pass, and its image does not depend on an
// earlier frame with them, whose arenas the backend keeps.
TEST(cpu_transparency, no_blend_draws)
{
    const prep::PreparedScene scene = layered_scene(layered_glasses());
    frame::FrameDesc opaque = frame_of(WIDTH, HEIGHT);
    add_draw(opaque, 0, 0, frame::DrawClass::Opaque);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> fresh = cpu_backend(pool);
    upload(*fresh, scene);
    const std::vector<uint8_t> base = bytes_of(fresh->render(opaque));
    ASSERT_TRUE(!has_pass(fresh->stats(), "transparency"));

    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    static_cast<void>(cpu->render(layered_frame({ 0, 1, 2 })));
    ASSERT_TRUE(has_pass(cpu->stats(), "transparency"));
    ASSERT_TRUE(bytes_of(cpu->render(opaque)) == base);
    ASSERT_TRUE(!has_pass(cpu->stats(), "transparency"));
}

// The second frame of one backend reuses the first one's arenas: rendering it allocates no more
// than the same frame without blend draws does.
TEST(cpu_transparency, arena_reuse)
{
#if RASTERMINAL_COUNTS_ALLOCATIONS
    const prep::PreparedScene scene = layered_scene(layered_glasses());
    frame::FrameDesc opaque = frame_of(WIDTH, HEIGHT);
    add_draw(opaque, 0, 0, frame::DrawClass::Opaque);
    const frame::FrameDesc blend = layered_frame({ 0, 1, 2 });
    platform::ThreadPool pool(4);
    const auto second_frame_allocations = [&pool, &scene](const frame::FrameDesc &f)
    {
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        static_cast<void>(cpu->render(f));
        allocations().store(0);
        counting().store(true);
        static_cast<void>(cpu->render(f));
        counting().store(false);
        return allocations().load();
    };
    const size_t without = second_frame_allocations(opaque);
    const size_t with = second_frame_allocations(blend);
    std::printf("cpu_transparency.arena_reuse: %zu allocations without blend draws, %zu with\n", without, with);
    ASSERT_EQ(with, without);
#else
    SKIP("a sanitizer runtime defines the global operator new");
#endif
}

// The blend-mode and order scenes on the GPU backend, within the parity limits.
TEST(cpu_transparency, gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    std::vector<std::pair<prep::PreparedScene, frame::FrameDesc>> cases;
    for (const BlendMode mode : { BlendMode::Blend, BlendMode::Additive, BlendMode::Multiply })
    {
        const prep::Material g = glass({ 0.9f, 0.5f, 0.2f }, 0.6f, mode);
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        cases.emplace_back(layered_scene({ g, g, g }), on_white(f));
    }
    cases.emplace_back(layered_scene(layered_glasses()), on_white(layered_frame({ 2, 0, 1 })));
    for (const auto &[scene, f] : cases)
    {
        upload(*cpu, scene);
        upload(*gpu, scene);
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
        const parity::DiffStats stats =
            parity::compare({ WIDTH, HEIGHT, on_cpu.data() }, { WIDTH, HEIGHT, on_gpu.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}

namespace
{
    // A material's layer block as the layer table stores it.
    template <class Params> void append_block(std::vector<uint32_t> &table, const Params &params)
    {
        const size_t at = table.size();
        table.resize(at + prep::block_words<Params>());
        std::memcpy(table.data() + at, &params, sizeof(Params));
    }

    // `m` letting `transmission` of the light through, covered as `coverage` says, with its block
    // appended to `scene`'s layer table.
    prep::Material
    transmissive(prep::Material m, float transmission, prep::AlphaClass coverage, prep::PreparedScene &scene)
    {
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = BlendMode::Transmission;
        m.coverage = coverage;
        m.layer_mask |= 1U << static_cast<uint32_t>(prep::Layer::Transmission);
        m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        append_block(scene.layer_table, prep::TransmissionParams{ .factor = transmission });
        scene.transmission.present = true;
        return m;
    }

    // `m`, made transmissive, with `volume` behind it, whose block follows the transmission block.
    prep::Material with_volume(prep::Material m, const prep::VolumeParams &volume, prep::PreparedScene &scene)
    {
        m.layer_mask |= 1U << static_cast<uint32_t>(prep::Layer::Volume);
        append_block(scene.layer_table, volume);
        scene.transmission.volume = true;
        return m;
    }

    // A transmission layer under the Unlit style: the base color c lets t through tinted by c and
    // shows (1 - t) c. The fragment keeps its coverage as an 8-bit code.
    Layer unlit_transmission(const DVec &c, double t, double a)
    {
        return { { (1.0 - t) * c[0], (1.0 - t) * c[1], (1.0 - t) * c[2] },
                 std::floor((a * 255.0) + 0.5) / 255.0,
                 BlendMode::Transmission,
                 { t * c[0], t * c[1], t * c[2] } };
    }

    // An opaque surface whose base color is its radiance.
    prep::Material flat(vec3 color)
    {
        prep::Material m;
        m.base_color = { color.x, color.y, color.z, 1.0f };
        m.unlit = true;
        return m;
    }

    prep::Material dielectric(vec3 color, float roughness)
    {
        prep::Material m;
        m.base_color = { color.x, color.y, color.z, 1.0f };
        m.metallic = 0.0f;
        m.roughness = roughness;
        return m;
    }

    frame::Light directional(vec3 travel, vec3 radiance)
    {
        frame::Light light;
        light.type = frame::LightType::Directional;
        light.direction = travel;
        light.radiance = radiance;
        return light;
    }

    DVec decoded(const Pixel &p)
    {
        return { ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0), ref::srgb_decode(p[2] / 255.0) };
    }

    constexpr DVec NEAR_COLOR = { 0.25, 0.5, 0.75 };
    constexpr DVec FAR_COLOR = { 1.0, 0.5, 0.25 };

    vec3 vec_of(const DVec &c)
    {
        return { static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]) };
    }

    // An opaque surface of radiance BEHIND over the left half of the view at depth 6 and, over the
    // middle, blend glass at depth 2 and transmissive surfaces at depths 3 and 4. The nearer
    // transmissive surface covers fully whatever its opacity, the farther one by its opacity.
    prep::PreparedScene transmission_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 0, 0, WIDTH / 2.0, HEIGHT, 6.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 56, 40, 2.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 4, 12, 60, 36, 3.0)));
        scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 12, 4, 52, 44, 4.0)));
        scene.materials = { flat(BEHIND), glass({ 0.5f, 0.25f, 0.125f }, 0.5f, BlendMode::Blend) };
        scene.materials.push_back(
            transmissive(glass(vec_of(NEAR_COLOR), 0.4f, BlendMode::Blend), 0.5f, prep::AlphaClass::Opaque, scene)
        );
        scene.materials.push_back(
            transmissive(glass(vec_of(FAR_COLOR), 0.5f, BlendMode::Blend), 0.75f, prep::AlphaClass::Blend, scene)
        );
        return scene;
    }

    frame::FrameDesc transmission_frame(frame::Style style)
    {
        frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
        f.look.style = style;
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        for (uint32_t i = 1; i < 4; ++i)
        {
            add_draw(f, i, i, frame::DrawClass::Blend);
        }
        return f;
    }
} // namespace

// Transmission layers composite exactly among blend fragments: each adds its coverage of S and
// scales T by (1 - a) + a W, front to back with the others. The Unlit style makes S and W the
// base color's shares.
TEST(cpu_transparency, transmission_composite)
{
    const prep::PreparedScene scene = transmission_scene();
    const frame::FrameDesc f = transmission_frame(frame::Style::Unlit);
    const std::vector<Layer> layers = { layer_of(scene.materials[1]), unlit_transmission(NEAR_COLOR, 0.5, 1.0),
                                        unlit_transmission(FAR_COLOR, 0.75, 0.5) };
    const Expected e = expected(layers, { dbl(BEHIND.x), dbl(BEHIND.y), dbl(BEHIND.z) });
    platform::ThreadPool pool(4);
    for (const render::CpuIsa isa : { render::CpuIsa::Best, render::CpuIsa::Baseline })
    {
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool, isa);
        upload(*cpu, scene);
        const std::vector<uint8_t> black = bytes_of(cpu->render(f));
        const size_t at = ((size_t{ 24 } * WIDTH) + 44) * 4;
        expect_display({ black[at], black[at + 1], black[at + 2], black[at + 3] }, e.on_black, "over black");
        const render::Image &white = cpu->render(on_white(f));
        expect_display(pixel(white, 20, 24), e.over_opaque, "over the opaque surface");
        expect_display(pixel(white, 44, 24), e.on_white, "over white");
    }
}

// A masked transmissive surface below its cutoff leaves the background as it is; above it, it
// covers fully whatever its opacity.
TEST(cpu_transparency, transmission_mask_coverage)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 0, 0, WIDTH / 2.0, HEIGHT, 3.0)));
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, WIDTH / 2.0, 0, WIDTH, HEIGHT, 3.0)));
    const vec3 color = vec_of(NEAR_COLOR);
    scene.materials.push_back(transmissive(glass(color, 0.25f, BlendMode::Blend), 0.5f, prep::AlphaClass::Mask, scene));
    scene.materials.push_back(transmissive(glass(color, 0.75f, BlendMode::Blend), 0.5f, prep::AlphaClass::Mask, scene));
    frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    add_draw(f, 1, 1, frame::DrawClass::Blend);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const Expected e = expected({ unlit_transmission(NEAR_COLOR, 0.5, 1.0) }, {});
    const std::vector<uint8_t> black = bytes_of(cpu->render(f));
    const render::Image &white = cpu->render(on_white(f));
    const auto black_at = [&black](uint32_t x, uint32_t y)
    {
        const size_t at = ((size_t{ y } * WIDTH) + x) * 4;
        return Pixel{ black[at], black[at + 1], black[at + 2], black[at + 3] };
    };
    expect_display(black_at(16, 24), { 0.0, 0.0, 0.0 }, "below the cutoff over black");
    expect_display(pixel(white, 16, 24), { 1.0, 1.0, 1.0 }, "below the cutoff over white");
    expect_display(black_at(48, 24), e.on_black, "above the cutoff over black");
    expect_display(pixel(white, 48, 24), e.on_white, "above the cutoff over white");
}

// The Solid style shows (1 - t) of the opaque surface's solid color and lets t of the background
// through, unrefracted, tinted by the material's base color factor with material colors and
// untinted with other colors.
TEST(cpu_transparency, transmission_solid_style)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 56, 40, 3.0)));
    const vec3 albedo = { 0.25f, 0.5f, 0.75f };
    scene.materials = { dielectric(albedo, 0.5f) };
    scene.materials.push_back(transmissive(dielectric(albedo, 0.5f), 0.4f, prep::AlphaClass::Opaque, scene));
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const frame::SolidLighting lighting : { frame::SolidLighting::Studio, frame::SolidLighting::Matcap })
    {
        for (const frame::SolidColor colors : { frame::SolidColor::Material, frame::SolidColor::Neutral })
        {
            frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
            f.look.style = frame::Style::Solid;
            f.look.solid_lighting = lighting;
            f.look.solid_color = colors;
            add_draw(f, 0, 0, frame::DrawClass::Opaque);
            const DVec solid = decoded(pixel(cpu->render(f), 32, 24));
            f.draws[0].material = 1;
            f.draws[0].draw_class = frame::DrawClass::Blend;
            const Pixel black = pixel(cpu->render(f), 32, 24);
            const Pixel white = pixel(cpu->render(on_white(f)), 32, 24);
            const DVec tint = colors == frame::SolidColor::Material
                                  ? DVec{ dbl(albedo.x), dbl(albedo.y), dbl(albedo.z) }
                                  : DVec{ 1.0, 1.0, 1.0 };
            DVec want{};
            DVec want_white{};
            for (size_t c = 0; c < 3; ++c)
            {
                want.at(c) = 0.6 * solid.at(c);
                want_white.at(c) = want.at(c) + (0.4 * tint.at(c));
            }
            const std::string where = "lighting " + std::to_string(static_cast<int>(lighting)) + ", colors " +
                                      std::to_string(static_cast<int>(colors));
            expect_display(black, want, where + " over black");
            expect_display(white, want_white, where + " over white");
        }
    }
}

// Under PBR without an environment, a dielectric shows the light its reflection and its
// transmission lobe take from a light in front and a light behind, with its diffuse lobe weighted
// by 1 - t, and the background's weight is t times the albedo times what the specular lobes leave,
// read from the BRDF table without image light. A metal lets nothing through.
TEST(cpu_transparency, transmission_lit)
{
    constexpr float transmission = 0.6f;
    constexpr float roughness = 0.5f;
    const vec3 albedo = { 0.9f, 0.6f, 0.3f };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 8, 8, 30, 40, 3.0)));
    scene.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 34, 8, 56, 40, 3.0)));
    prep::Material metal = dielectric(albedo, roughness);
    metal.metallic = 1.0f;
    scene.materials.push_back(transmissive(dielectric(albedo, roughness), transmission, prep::AlphaClass::Opaque, scene)
    );
    scene.materials.push_back(transmissive(metal, transmission, prep::AlphaClass::Opaque, scene));
    platform::ThreadPool pool(4);
    scene.brdf_table = prep::brdf_table(&pool);
    const vec3 front_radiance = { 1.0f, 0.9f, 0.8f };
    const vec3 back_radiance = { 0.3f, 0.4f, 0.5f };
    frame::FrameDesc f = frame_of(WIDTH, HEIGHT);
    f.lights = { directional({ 0.0f, 0.0f, -1.0f }, front_radiance), directional({ 0.0f, 0.0f, 1.0f }, back_radiance) };
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    add_draw(f, 1, 1, frame::DrawClass::Blend);

    constexpr uint32_t x = 20;
    constexpr uint32_t y = 24;
    const vec3 p = at_pixel(WIDTH, HEIGHT, x + 0.5, y + 0.5, 3.0);
    const double length = std::sqrt(dbl((p.x * p.x) + (p.y * p.y) + (p.z * p.z)));
    const DVec v = { -dbl(p.x) / length, -dbl(p.y) / length, -dbl(p.z) / length };
    const DVec n = { 0.0, 0.0, 1.0 };
    const double n_dot_v = v[2];
    DVec surface{};
    for (const frame::Light &light : f.lights)
    {
        const DVec l = { -dbl(light.direction.x), -dbl(light.direction.y), -dbl(light.direction.z) };
        const DVec sum = { l[0] + v[0], l[1] + v[1], l[2] + v[2] };
        const double inv = 1.0 / std::sqrt(ref::dot(sum, sum));
        const DVec h = { sum[0] * inv, sum[1] * inv, sum[2] * inv };
        const std::array<double, shared_math_cases::SHARED_INPUTS> reflected = {
            dbl(albedo.x),           dbl(albedo.y),
            dbl(albedo.z),           0.0,
            dbl(roughness),          1.5,
            clamp01(ref::dot(n, l)), n_dot_v,
            clamp01(ref::dot(n, h)), clamp01(ref::dot(v, h)),
            1.0 - dbl(transmission)
        };
        const std::array<double, shared_math_cases::SHARED_INPUTS> through = {
            dbl(albedo.x), dbl(albedo.y),  dbl(albedo.z), dbl(transmission),
            0.0,           dbl(roughness), 1.5,           n[0],
            n[1],          n[2],           v[0],          v[1],
            v[2],          l[0],           l[1],          l[2]
        };
        const DVec r = ref::brdf_direct(reflected);
        const DVec t = ref::transmission_btdf(through);
        const DVec radiance = { dbl(light.radiance.x), dbl(light.radiance.y), dbl(light.radiance.z) };
        for (size_t c = 0; c < 3; ++c)
        {
            surface.at(c) += (r.at(c) + t.at(c)) * radiance.at(c);
        }
    }
    const std::array<double, 2> table = render_test::table_at(*scene.brdf_table, n_dot_v, dbl(roughness));
    const double f0 = ref::f0_from_ior(1.5);
    const double single = ref::fss_ess(f0, dbl(roughness), n_dot_v, table[0], table[1]);
    const double remainder = 1.0 - single - ref::fms_ems(f0, single, table[0], table[1]);
    const DVec tint = { dbl(albedo.x), dbl(albedo.y), dbl(albedo.z) };
    DVec through_white{};
    for (size_t c = 0; c < 3; ++c)
    {
        through_white.at(c) = surface.at(c) + (dbl(transmission) * tint.at(c) * remainder);
    }

    for (const render::CpuIsa isa : { render::CpuIsa::Best, render::CpuIsa::Baseline })
    {
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool, isa);
        upload(*cpu, scene);
        const std::vector<uint8_t> black = bytes_of(cpu->render(f));
        const render::Image &white = cpu->render(on_white(f));
        const size_t at = ((size_t{ y } * WIDTH) + x) * 4;
        expect_display({ black[at], black[at + 1], black[at + 2], black[at + 3] }, surface, "dielectric over black");
        expect_display(pixel(white, x, y), through_white, "dielectric over white");
        const size_t metal_at = ((size_t{ y } * WIDTH) + 44) * 4;
        ASSERT_TRUE(
            pixel(white, 44, y) ==
            (Pixel{ black[metal_at], black[metal_at + 1], black[metal_at + 2], black[metal_at + 3] })
        );
    }
}

// The weight of the background needs the BRDF table under PBR, and only there.
TEST(cpu_transparency, transmission_needs_brdf_table)
{
    const prep::PreparedScene scene = transmission_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    bool threw = false;
    try
    {
        static_cast<void>(cpu->render(transmission_frame(frame::Style::Pbr)));
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);
    static_cast<void>(cpu->render(transmission_frame(frame::Style::Unlit)));
}

// Fragments of scenes with transmission keep their extras in a side array, which the arenas grow
// with them and keep between frames, and which goes with the scene.
TEST(cpu_transparency, transmission_side_array)
{
#if RASTERMINAL_COUNTS_ALLOCATIONS
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    // One tile with a fragment at every pixel, so one slot's arena grows once, to TILE_PIXELS.
    prep::PreparedScene plain;
    plain.meshes.push_back(mesh_of(rect(width, height, 0, 0, width, height, 3.0)));
    plain.materials = { glass({ 0.25f, 0.5f, 0.75f }, 0.5f, BlendMode::Blend) };
    prep::PreparedScene through;
    through.meshes = plain.meshes;
    through.materials.push_back(transmissive(plain.materials[0], 0.5f, prep::AlphaClass::Opaque, through));
    frame::FrameDesc f = frame_of(width, height);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    platform::ThreadPool pool(1);

    // The bytes each of two frames leaves allocated, from a new backend with `first` uploaded, and
    // the bytes the backend holds once `second` replaces it, before its first frame.
    struct Measured
    {
        std::array<size_t, 2> frames{};
        size_t kept = 0;
    };
    const auto measure = [&pool, &f](const prep::PreparedScene &first, const prep::PreparedScene &second)
    {
        Measured m;
        const size_t before = live_bytes().load();
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, first);
        for (size_t &bytes : m.frames)
        {
            const size_t start = live_bytes().load();
            static_cast<void>(cpu->render(f));
            bytes = live_bytes().load() - start;
        }
        upload(*cpu, second);
        m.kept = live_bytes().load() - before;
        return m;
    };
    const Measured plain_only = measure(plain, plain);
    const Measured with_extras = measure(through, plain);
    ASSERT_EQ(
        with_extras.frames[0] - plain_only.frames[0],
        size_t{ render::cpu::TILE_PIXELS } * sizeof(render::cpu::FragmentExtras)
    );
    ASSERT_EQ(with_extras.frames[1], plain_only.frames[1]);
    ASSERT_EQ(with_extras.kept, plain_only.kept);
#else
    SKIP("a sanitizer runtime defines the global operator new");
#endif
}

// Refraction that cannot happen costs nothing: thin smooth glass builds no backdrop. A volume adds
// the backdrop's bytes per render pixel to the limits and allocates its level 0 and depths in the
// first frame and nothing in the next, release_targets frees them, and styles other than PBR
// build none.
TEST(cpu_transparency, refraction_cost)
{
#if RASTERMINAL_COUNTS_ALLOCATIONS
    using refraction_cases::dielectric;
    using refraction_cases::WHITE;
    platform::ThreadPool pool(1);
    prep::PreparedScene thin;
    thin.meshes = { refraction_cases::square(-2.0) };
    thin.materials.push_back(refraction_cases::transmissive(dielectric(WHITE), 1.0, prep::AlphaClass::Opaque, thin));
    thin.brdf_table = prep::brdf_table(&pool);
    prep::PreparedScene deep;
    deep.meshes = thin.meshes;
    deep.materials.push_back(refraction_cases::with_volume(dielectric(WHITE), 1.0, deep));
    deep.brdf_table = thin.brdf_table;
    frame::FrameDesc f = refraction_cases::frame_of(refraction_cases::BACKGROUND);
    refraction_cases::add_all(f, thin);

    // The bytes each of two frames leaves allocated, and those release_targets leaves of what the
    // frames allocated, on a new backend with `scene` uploaded.
    struct Measured
    {
        render::Limits limits;
        std::array<size_t, 2> frames{};
        size_t kept = 0;
        bool backdrop = false;
        bool mips = false;
    };
    const auto measure = [&pool, &f](const prep::PreparedScene &scene)
    {
        Measured m;
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        refraction_cases::upload(*cpu, scene);
        m.limits = cpu->limits();
        const size_t uploaded = live_bytes().load();
        for (size_t &bytes : m.frames)
        {
            const size_t start = live_bytes().load();
            static_cast<void>(cpu->render(f));
            bytes = live_bytes().load() - start;
        }
        m.backdrop = refraction_cases::has_pass(*cpu, "backdrop");
        m.mips = refraction_cases::has_pass(*cpu, "backdrop mips");
        cpu->release_targets();
        m.kept = live_bytes().load() - uploaded;
        for (const frame::Style style : { frame::Style::Solid, frame::Style::Unlit })
        {
            frame::FrameDesc styled = f;
            styled.look.style = style;
            static_cast<void>(cpu->render(styled));
            ASSERT_FALSE(refraction_cases::has_pass(*cpu, "backdrop"));
        }
        return m;
    };
    const Measured without = measure(thin);
    const Measured with = measure(deep);
    ASSERT_FALSE(without.backdrop);
    ASSERT_TRUE(with.backdrop);
    ASSERT_FALSE(with.mips);
    ASSERT_EQ(
        with.limits.target_bytes_per_pixel, without.limits.target_bytes_per_pixel + render::BACKDROP_BYTES_PER_PIXEL
    );
    // Level 0 and the depths, the slots' backdrop depth plane and a flag per tile.
    constexpr size_t pixels = size_t{ refraction_cases::WIDTH } * refraction_cases::HEIGHT;
    const size_t backdrop = with.frames[0] - without.frames[0];
    ASSERT_TRUE(backdrop >= pixels * 12);
    ASSERT_TRUE(backdrop <= (pixels * 12) + (render::cpu::TILE_PIXELS * sizeof(float)) + 64);
    ASSERT_EQ(with.frames[1], without.frames[1]);
    ASSERT_EQ(with.kept, without.kept);
#else
    SKIP("a sanitizer runtime defines the global operator new");
#endif
}

// The arena cap counts each fragment's extras in scenes with transmission: four full-frame layers
// give a tile row 128 fragments, which fit a cap of 128 plain fragments but not 128 with extras.
TEST(cpu_transparency, transmission_arena_limit)
{
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    constexpr uint32_t layers = 4;
    prep::PreparedScene plain;
    for (uint32_t i = 0; i < layers; ++i)
    {
        plain.meshes.push_back(mesh_of(rect(width, height, 0, 0, width, height, 2.0 + (i * 0.1))));
        plain.materials.push_back(glass({ 0.3f + (0.1f * static_cast<float>(i)), 0.6f, 0.9f }, 0.4f, BlendMode::Blend));
    }
    prep::PreparedScene through;
    through.meshes = plain.meshes;
    for (const prep::Material &m : plain.materials)
    {
        through.materials.push_back(transmissive(m, 0.5f, prep::AlphaClass::Blend, through));
    }
    frame::FrameDesc f = frame_of(width, height);
    f.look.style = frame::Style::Unlit;
    for (uint32_t i = 0; i < layers; ++i)
    {
        add_draw(f, i, i, frame::DrawClass::Blend);
    }
    constexpr uint64_t row = uint64_t{ width } * layers;
    constexpr uint64_t fragment_bytes = sizeof(render::cpu::Fragment) + sizeof(uint32_t);
    platform::ThreadPool pool(4);
    const auto render_capped = [&pool, &f](const prep::PreparedScene &scene, uint64_t arena_bytes, bool &truncated)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::cpu::create_cpu_backend(pool, render::CpuOptions{}, arena_bytes);
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        upload(**made, scene);
        std::vector<uint8_t> image = bytes_of((*made)->render(f));
        truncated = (*made)->stats().truncated;
        return image;
    };
    bool truncated = false;
    static_cast<void>(render_capped(plain, row * fragment_bytes, truncated));
    ASSERT_FALSE(truncated);
    static_cast<void>(render_capped(through, row * fragment_bytes, truncated));
    ASSERT_TRUE(truncated);
    const std::vector<uint8_t> fits =
        render_capped(through, row * (fragment_bytes + sizeof(render::cpu::FragmentExtras)), truncated);
    ASSERT_FALSE(truncated);
    ASSERT_TRUE(fits == render_capped(through, 0, truncated));
}

// Transmission scenes on the GPU backend, within the parity limits: the exact layers under each
// style, and under PBR lit dielectrics with point lights on both sides, one with a volume.
TEST(cpu_transparency, transmission_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    std::vector<std::pair<prep::PreparedScene, frame::FrameDesc>> cases;
    for (const frame::Style style : { frame::Style::Unlit, frame::Style::Solid })
    {
        cases.emplace_back(transmission_scene(), on_white(transmission_frame(style)));
    }

    prep::PreparedScene lit;
    lit.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 4, 4, 30, 44, 3.0)));
    lit.meshes.push_back(mesh_of(rect(WIDTH, HEIGHT, 34, 4, 60, 44, 3.0)));
    lit.materials.push_back(transmissive(dielectric({ 0.9f, 0.6f, 0.3f }, 0.3f), 0.8f, prep::AlphaClass::Opaque, lit));
    lit.materials.push_back(with_volume(
        transmissive(dielectric({ 0.8f, 0.9f, 0.7f }, 0.2f), 0.9f, prep::AlphaClass::Opaque, lit),
        prep::VolumeParams{
            .thickness = 0.5f, .attenuation_distance = 1.0f, .attenuation_color = { 0.8f, 0.5f, 0.3f } },
        lit
    ));
    lit.brdf_table = prep::brdf_table(&pool);
    frame::FrameDesc lit_frame = on_white(frame_of(WIDTH, HEIGHT));
    frame::Light front;
    front.position = { 0.5f, 0.5f, -1.0f };
    front.radiance = { 2.0f, 2.0f, 2.0f };
    frame::Light back;
    back.position = { -0.3f, 0.2f, -4.5f };
    back.radiance = { 3.0f, 2.5f, 2.0f };
    lit_frame.lights = { front, back };
    add_draw(lit_frame, 0, 0, frame::DrawClass::Blend);
    add_draw(lit_frame, 1, 1, frame::DrawClass::Blend);
    cases.emplace_back(std::move(lit), lit_frame);

    for (const auto &[scene, f] : cases)
    {
        upload(*cpu, scene);
        upload(*gpu, scene);
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
        const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
        const parity::DiffStats stats =
            parity::compare({ WIDTH, HEIGHT, on_cpu.data() }, { WIDTH, HEIGHT, on_gpu.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}
