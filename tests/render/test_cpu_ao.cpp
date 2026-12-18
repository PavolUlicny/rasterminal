#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/prepared_scene.h"
#include "src/render/ao.h"
#include "src/render/backend.h"
#include "src/render/background.h"
#include "src/render/cpu/front_end.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shade_inputs.h"
#include "src/render/cpu/shading.h"
#include "src/render/image.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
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

// The host references are double and need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using DVec = std::array<double, 3>;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr float ZFAR = 100.0f;
    // The world radius of the scenes, which AO scales by its radius multiplier, and a larger one
    // for the creases, which it darkens over enough pixels to measure.
    constexpr float RADIUS = 0.25f;
    constexpr double EFFECT = 0.25 * 1.457;
    constexpr float CREASE_RADIUS = 0.5f;
    constexpr double CREASE_EFFECT = 0.5 * 1.457;

    double dbl(float f)
    {
        return static_cast<double>(f);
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

    // The eye at the camera-relative origin looking down -Z turned down by `pitch` radians, a black
    // background, no tone mapping, no lights and no environment, AO on.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, float pitch, bool orthographic = false)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        f.look.ao = true;
        f.ao_radius = RADIUS;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(3.0f, aspect, ZNEAR, ZFAR)
                                    : perspective_reverse_z(YFOV, aspect, ZNEAR);
        v.projection_kind = orthographic ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        // Rows of the view are the camera's axes in the world: x, then y and z turned about x.
        const float c = std::cos(pitch);
        const float s = std::sin(pitch);
        v.view = mat4::identity();
        v.view.m[1][1] = c;
        v.view.m[2][1] = -s;
        v.view.m[1][2] = s;
        v.view.m[2][2] = c;
        v.inverse_view = mat4::identity();
        v.inverse_view.m[1][1] = c;
        v.inverse_view.m[1][2] = -s;
        v.inverse_view.m[2][1] = s;
        v.inverse_view.m[2][2] = c;
        v.znear = ZNEAR;
        v.render_width = width;
        v.render_height = height;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    frame::InstanceTransform identity()
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        return t;
    }

    void add_draw(frame::FrameDesc &f, uint32_t mesh, uint32_t material)
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        f.draws.push_back(draw);
        f.instances.push_back(identity());
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // Rectangles with corners c, c + u, c + u + v and c + v, facing along u x v, in one primitive.
    struct Rect
    {
        vec3 c;
        vec3 u;
        vec3 v;
    };

    prep::PreparedMesh mesh_of(const std::vector<Rect> &rects)
    {
        prep::PreparedPrimitive p;
        for (const Rect &r : rects)
        {
            const auto first = static_cast<uint32_t>(p.positions.size());
            p.positions.push_back(r.c);
            p.positions.push_back(r.c + r.u);
            p.positions.push_back(r.c + r.u + r.v);
            p.positions.push_back(r.c + r.v);
            p.normals.insert(p.normals.end(), 4, normalize(cross(r.u, r.v)));
            for (const uint32_t k : { 0U, 1U, 2U, 0U, 2U, 3U })
            {
                p.indices.push_back(first + k);
            }
        }
        p.uvs.emplace_back(p.positions.size(), vec2{ 0.0f, 0.0f });
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // An axis-aligned box from `low` to `high` with outward faces.
    std::vector<Rect> box(vec3 low, vec3 high)
    {
        const vec3 d = high - low;
        const vec3 x{ d.x, 0.0f, 0.0f };
        const vec3 y{ 0.0f, d.y, 0.0f };
        const vec3 z{ 0.0f, 0.0f, d.z };
        return { { low, y, x }, { low + z, x, y }, { low, z, y }, { low + x, y, z }, { low, x, z }, { low + y, z, x } };
    }

    // The floor at y = -1.5 from the eye to z = -6, where a wall `height` tall faces the eye: a
    // crease seen from its open side.
    std::vector<Rect> corner(float height)
    {
        return { { { -6.0f, -1.5f, 0.0f }, { 12.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, -6.0f } },
                 { { -6.0f, -1.5f, -6.0f }, { 12.0f, 0.0f, 0.0f }, { 0.0f, height, 0.0f } } };
    }

    // The same crease cut short so it stays near the view axis of a camera pitched by 0.4. The
    // slices follow screen directions, which bunch up across the view ray's tilt once projected
    // about it, where an open plane's projected normal is shortest, so a plane far off the axis
    // integrates below 1: the full crease's open floor falls to 250.
    std::vector<Rect> framed_corner(float height)
    {
        return { { { -1.8f, -1.5f, -3.2f }, { 3.6f, 0.0f, 0.0f }, { 0.0f, 0.0f, -2.8f } },
                 { { -1.8f, -1.5f, -6.0f }, { 3.6f, 0.0f, 0.0f }, { 0.0f, height, 0.0f } } };
    }

    prep::Material material(float base, float roughness = 1.0f)
    {
        prep::Material m;
        m.base_color = { base, base, base, 1.0f };
        m.metallic = 0.0f;
        m.roughness = roughness;
        return m;
    }

    prep::PreparedScene scene_of(std::vector<prep::PreparedMesh> meshes)
    {
        prep::PreparedScene scene;
        scene.meshes = std::move(meshes);
        scene.materials.push_back(material(0.8f));
        return scene;
    }

    // An environment of constant radiance `level` in every direction, so AO is the only variation
    // of its light.
    prep::Environment white_environment(float level)
    {
        constexpr uint32_t width = 32;
        constexpr uint32_t height = width / 2;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        scene::ImageLevel pixels;
        pixels.width = width;
        pixels.height = height;
        pixels.pixels.resize(size_t{ width } * height * 16);
        const std::array<float, 4> texel = { level, level, level, 1.0f };
        for (size_t i = 0; i < size_t{ width } * height; ++i)
        {
            std::memcpy(pixels.pixels.data() + (i * 16), texel.data(), 16);
        }
        image.levels.push_back(std::move(pixels));
        platform::ThreadPool pool(4);
        platform::Expected<prep::Environment, std::string> env = prep::prepare_environment(image, &pool, nullptr);
        if (!env)
        {
            ASSERT_FAIL("prepare_environment failed: " + env.error());
        }
        return std::move(*env);
    }

    void light_by_environment(prep::PreparedScene &scene, frame::FrameDesc &f)
    {
        static const prep::Environment env = white_environment(0.4f);
        static const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(nullptr);
        scene.environments = { env };
        scene.brdf_table = table;
        f.look.environment = 0;
    }

    // What the AO kernels of one level leave for a frame: per render pixel, its stored depth, its
    // view-space position (empty pixels hold NaN), its main pass code and its final code (empty
    // pixels hold 0), and the instance it shows.
    struct AoCodes
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<float> depth;
        std::vector<DVec> world;
        std::vector<uint8_t> raw;
        std::vector<uint8_t> final;
        std::vector<uint32_t> instance;

        [[nodiscard]] size_t at(uint32_t x, uint32_t y) const { return (size_t{ y } * width) + x; }
        [[nodiscard]] bool covered(uint32_t x, uint32_t y) const { return depth[at(x, y)] != 0.0f; }
    };

    // The camera-relative world position at render pixel (x, y) and reverse-Z depth z.
    DVec world_at(const frame::FrameDesc &f, uint32_t x, uint32_t y, float z)
    {
        const frame::View &v = f.view;
        const std::array<double, 4> ndc = { ((x + 0.5) * 2.0 / v.output_width) - 1.0,
                                            1.0 - ((y + 0.5) * 2.0 / v.output_height), dbl(z), 1.0 };
        std::array<double, 4> h{};
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                h.at(r) += dbl(v.inverse_projection.m[c][r]) * ndc.at(c);
            }
        }
        DVec world{};
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                world.at(r) += dbl(v.inverse_view.m[c][r]) * h.at(c) / h[3];
            }
        }
        return world;
    }

    AoCodes ao_codes(
        const prep::PreparedScene &scene,
        const frame::FrameDesc &f,
        render::CpuIsa isa = render::CpuIsa::Best,
        uint32_t slices = render::AO_SLICES,
        uint32_t steps = render::AO_STEPS
    )
    {
        const render::cpu::Kernels &kernels = **render::cpu::select_kernels(isa);
        platform::ThreadPool pool(4);
        platform::Progress progress;
        render::cpu::ShadeScene shade;
        shade.upload(scene, uint64_t{ 1 } << 32U, pool, progress);
        render::cpu::ShadeFrameTables tables;
        const render::cpu::ShadeFrame frame =
            tables.build(f, &scene, shade, render::background_of(f, render::EnvironmentSource::None, 1.0f), pool);
        render::cpu::FrontEnd front;
        const uint32_t width = f.view.output_width;
        const uint32_t height = f.view.output_height;
        front.run(f, &scene, width, height, kernels, pool);
        const uint32_t tiles_x = front.tiles_x();
        const size_t tiles = size_t{ tiles_x } * ((height + render::cpu::TILE_SIZE - 1) / render::cpu::TILE_SIZE);
        render::cpu::AoTargets targets;
        const render::cpu::AoFrame ao = targets.fit(f, tiles_x, 1, slices, steps);

        AoCodes out;
        out.width = width;
        out.height = height;
        out.depth.assign(size_t{ width } * height, 0.0f);
        out.world.assign(out.depth.size(), DVec{ std::numeric_limits<double>::quiet_NaN() });
        out.raw.assign(out.depth.size(), uint8_t{ 0 });
        out.final.assign(out.depth.size(), uint8_t{ 0 });
        out.instance.assign(out.depth.size(), render::cpu::NO_GEOMETRY);
        std::array<float, render::cpu::TILE_PIXELS> depth{};
        std::array<uint32_t, render::cpu::TILE_PIXELS> instance{};
        std::array<uint32_t, render::cpu::TILE_PIXELS> primitive{};
        std::array<uint8_t, render::cpu::TILE_PIXELS> codes{};
        std::vector<float> halo(render::cpu::AO_HALO_FLOATS);
        const auto job = [&](size_t t)
        {
            return render::cpu::TileJob{ .chunks = front.chunks().data(),
                                         .chunk_count = front.chunks().size(),
                                         .tile = static_cast<uint32_t>(t),
                                         .x = static_cast<uint32_t>(t % tiles_x) * render::cpu::TILE_SIZE,
                                         .y = static_cast<uint32_t>(t / tiles_x) * render::cpu::TILE_SIZE,
                                         .depth = depth.data(),
                                         .instance = instance.data(),
                                         .primitive = primitive.data(),
                                         .shade = &frame };
        };
        for (size_t t = 0; t < tiles; ++t)
        {
            const render::cpu::TileJob tile = job(t);
            kernels.raster_tile(tile);
            kernels.ao_prepass_tile(frame, ao, tile);
            for (uint32_t i = 0; i < render::cpu::TILE_PIXELS; ++i)
            {
                const uint32_t x = tile.x + (i % render::cpu::TILE_SIZE);
                const uint32_t y = tile.y + (i / render::cpu::TILE_SIZE);
                if (x < width && y < height)
                {
                    out.instance[out.at(x, y)] = instance.at(i);
                }
            }
        }
        for (size_t t = 0; t < tiles; ++t)
        {
            kernels.ao_tile(ao, job(t));
        }
        for (size_t t = 0; t < tiles; ++t)
        {
            const render::cpu::TileJob tile = job(t);
            kernels.ao_denoise_tile(ao, tile, halo.data(), codes.data());
            for (uint32_t i = 0; i < render::cpu::TILE_PIXELS; ++i)
            {
                const uint32_t x = tile.x + (i % render::cpu::TILE_SIZE);
                const uint32_t y = tile.y + (i / render::cpu::TILE_SIZE);
                if (x >= width || y >= height)
                {
                    continue;
                }
                const size_t plane = (size_t{ y } * ao.stride) + render::cpu::AO_MARGIN + x;
                const size_t at = out.at(x, y);
                out.depth[at] = ao.depth[plane];
                if (out.depth[at] != 0.0f)
                {
                    out.world[at] = world_at(f, x, y, out.depth[at]);
                    out.raw[at] = ao.raw[plane];
                    out.final[at] = codes.at(i);
                }
            }
        }
        return out;
    }

    double distance_to_crease(const DVec &p)
    {
        return std::hypot(p[1] + 1.5, p[2] + 6.0);
    }

    // The mean final code of the covered pixels of row y in the middle half of the columns whose
    // surface `on` accepts, or nullopt when some covered pixel there is on the other surface.
    template <class F> std::optional<double> row_mean(const AoCodes &a, uint32_t y, F on)
    {
        double sum = 0.0;
        uint32_t count = 0;
        for (uint32_t x = a.width / 4; x < 3 * a.width / 4; ++x)
        {
            if (!a.covered(x, y))
            {
                continue;
            }
            if (!on(a.world[a.at(x, y)]))
            {
                return std::nullopt;
            }
            sum += a.final[a.at(x, y)];
            ++count;
        }
        if (count == 0)
        {
            return std::nullopt;
        }
        return sum / count;
    }

    // The crease's shape: AO falls toward the crease on both surfaces, row by row, and every pixel
    // whose denoise reads only pixels farther than the effect radius from the crease is open.
    void expect_crease(const AoCodes &a)
    {
        const auto wall = [](const DVec &p) { return p[2] < -5.999; };
        const auto floor = [](const DVec &p) { return p[1] < -1.499; };
        std::optional<double> above;
        uint32_t wall_rows = 0;
        double lowest = 255.0;
        for (uint32_t y = 0; y < a.height; ++y)
        {
            const std::optional<double> mean = row_mean(a, y, wall);
            if (!mean)
            {
                continue;
            }
            if (above && *mean > *above)
            {
                ASSERT_FAIL("wall row " + std::to_string(y) + " rises toward the crease: " + std::to_string(*mean));
            }
            above = mean;
            lowest = std::min(lowest, *mean);
            ++wall_rows;
        }
        std::optional<double> below;
        uint32_t floor_rows = 0;
        for (uint32_t y = a.height; y-- > 0;)
        {
            const std::optional<double> mean = row_mean(a, y, floor);
            if (!mean)
            {
                continue;
            }
            if (below && *mean > *below)
            {
                ASSERT_FAIL("floor row " + std::to_string(y) + " rises toward the crease: " + std::to_string(*mean));
            }
            below = mean;
            lowest = std::min(lowest, *mean);
            ++floor_rows;
        }
        ASSERT_TRUE(wall_rows > 5 && floor_rows > 5);
        ASSERT_TRUE(lowest < 200.0);
        uint32_t open = 0;
        for (uint32_t y = 0; y < a.height; ++y)
        {
            for (uint32_t x = 0; x < a.width; ++x)
            {
                if (!a.covered(x, y))
                {
                    continue;
                }
                bool far = true;
                for (uint32_t qy = y >= 2 ? y - 2 : 0; qy <= std::min(y + 2, a.height - 1); ++qy)
                {
                    for (uint32_t qx = x >= 2 ? x - 2 : 0; qx <= std::min(x + 2, a.width - 1); ++qx)
                    {
                        far = far &&
                              (!a.covered(qx, qy) || distance_to_crease(a.world[a.at(qx, qy)]) > CREASE_EFFECT * 1.001);
                    }
                }
                if (far)
                {
                    ASSERT_EQ(int{ a.final[a.at(x, y)] }, 255);
                    ++open;
                }
            }
        }
        ASSERT_TRUE(open > 100);
    }

    // Whether pixel i of two RGBA8 images is the same.
    bool same_pixel(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, size_t i)
    {
        return std::memcmp(a.data() + (i * 4), b.data() + (i * 4), 4) == 0;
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

    // Bytes the heap holds allocated, where the C library or the sanitizer reports them.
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

    // A unit box standing on the ground at y = -1.5, four units ahead.
    frame::FrameDesc ground_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height, 0.4f);
        f.look.background_colors = { vec3{ 0.5f, 0.5f, 0.5f }, vec3{ 0.5f, 0.5f, 0.5f } };
        f.ground.on = true;
        f.ground.center = { 0.0f, -1.5f, -4.0f };
        f.ground.half_extent = 20.0f;
        add_draw(f, 0, 0);
        return f;
    }

    prep::PreparedScene ground_scene()
    {
        return scene_of({ mesh_of(box({ -0.5f, -1.5f, -4.5f }, { 0.5f, -0.5f, -3.5f })) });
    }
} // namespace

// A plane facing the camera with nothing near it: every slice is open. It stays within 30 degrees
// of the view axis; past that the screen-space slices integrate an open plane below 1 (framed_corner).
TEST(cpu_ao, open_plane)
{
    const prep::PreparedScene scene =
        scene_of({ mesh_of({ { { -1.7f, -1.3f, -4.0f }, { 3.4f, 0.0f, 0.0f }, { 0.0f, 2.6f, 0.0f } } }) });
    frame::FrameDesc f = frame_of(96, 72, 0.0f);
    add_draw(f, 0, 0);
    const AoCodes a = ao_codes(scene, f);
    uint32_t covered = 0;
    for (size_t i = 0; i < a.final.size(); ++i)
    {
        if (a.depth[i] != 0.0f)
        {
            ASSERT_EQ(int{ a.final[i] }, 255);
            ++covered;
        }
    }
    ASSERT_TRUE(covered > 2000);
}

// The plane turned 60 degrees from the view: the projected normal and the sign of its angle keep
// open slices open.
TEST(cpu_ao, tilted_plane)
{
    const float c = std::cos(std::numbers::pi_v<float> / 3.0f);
    const float s = std::sin(std::numbers::pi_v<float> / 3.0f);
    for (const float side : { 1.0f, -1.0f })
    {
        // Normal (side sin 60, 0, cos 60) through (0, 0, -6), near the view axis as in open_plane.
        const vec3 u{ 4.0f * c, 0.0f, -4.0f * side * s };
        const vec3 v{ 0.0f, 3.0f, 0.0f };
        const prep::PreparedScene scene = scene_of({ mesh_of({ { vec3{ 0.0f, -1.5f, -6.0f } - (u * 0.5f), u, v } }) });
        frame::FrameDesc f = frame_of(128, 96, 0.0f);
        add_draw(f, 0, 0);
        const AoCodes a = ao_codes(scene, f);
        uint32_t covered = 0;
        for (size_t i = 0; i < a.final.size(); ++i)
        {
            if (a.depth[i] != 0.0f)
            {
                ASSERT_TRUE(a.final[i] >= 250);
                ++covered;
            }
        }
        ASSERT_TRUE(covered > 1000);
    }
}

TEST(cpu_ao, corner)
{
    const prep::PreparedScene scene = scene_of({ mesh_of(framed_corner(1.4f)) });
    frame::FrameDesc f = frame_of(128, 96, 0.4f);
    f.ao_radius = CREASE_RADIUS;
    add_draw(f, 0, 0);
    expect_crease(ao_codes(scene, f));
}

TEST(cpu_ao, orthographic)
{
    const prep::PreparedScene scene = scene_of({ mesh_of(framed_corner(1.4f)) });
    frame::FrameDesc f = frame_of(128, 96, 0.4f, true);
    f.ao_radius = CREASE_RADIUS;
    add_draw(f, 0, 0);
    const AoCodes a = ao_codes(scene, f);
    for (size_t i = 0; i < a.depth.size(); ++i)
    {
        if (a.depth[i] != 0.0f)
        {
            ASSERT_TRUE(std::isfinite(a.world[i][0]) && std::isfinite(a.world[i][1]) && std::isfinite(a.world[i][2]));
        }
    }
    expect_crease(a);
}

// A narrow strip in front of a wall: just beyond the effect radius it leaves the wall's AO as it
// is without the strip, just inside it darkens the wall beside it. At 0.9 of the radius the
// falloff weighs the strip by 0.16 and the wall darkens by up to 3 codes; at 0.95 (weight 0.08)
// the change rounds away after the denoise. The screen radius is 16 pixels here; at 96 x 72 it is
// 4, and no strip farther than 0.7 of the radius shows.
TEST(cpu_ao, radius)
{
    const Rect wall = { { -2.4f, -1.8f, -6.0f }, { 4.8f, 0.0f, 0.0f }, { 0.0f, 3.6f, 0.0f } };
    frame::FrameDesc f = frame_of(384, 288, 0.0f);
    add_draw(f, 0, 0);
    const AoCodes alone = ao_codes(scene_of({ mesh_of({ wall }) }), f);
    for (const double gap : { 1.05, 0.9 })
    {
        const auto z = static_cast<float>(-6.0 + (gap * EFFECT));
        const AoCodes a = ao_codes(
            scene_of({ mesh_of({ wall, { { -0.2f, -1.2f, z }, { 0.4f, 0.0f, 0.0f }, { 0.0f, 2.4f, 0.0f } } }) }), f
        );
        int darkest = 0;
        for (size_t i = 0; i < a.final.size(); ++i)
        {
            if (a.depth[i] != 0.0f && a.world[i][2] < -5.999)
            {
                ASSERT_TRUE(a.final[i] <= alone.final[i]);
                darkest = std::max(darkest, int{ alone.final[i] } - int{ a.final[i] });
            }
        }
        ASSERT_TRUE(gap > 1.0 ? darkest == 0 : darkest >= 2);
    }
}

// Along rows parallel to a low wall the surface's AO is uniform, so the main pass's codes vary
// only by the noise pattern, which the denoise cancels.
TEST(cpu_ao, pattern)
{
    const prep::PreparedScene scene = scene_of({ mesh_of(framed_corner(0.4f)) });
    frame::FrameDesc f = frame_of(128, 96, 0.4f);
    f.ao_radius = CREASE_RADIUS;
    add_draw(f, 0, 0);
    const AoCodes a = ao_codes(scene, f);
    const auto floor = [](const DVec &p) { return p[1] < -1.499; };
    uint32_t rows = 0;
    for (uint32_t y = 0; y < a.height; ++y)
    {
        const std::optional<double> mean = row_mean(a, y, floor);
        if (!mean || *mean >= 245.0)
        {
            continue;
        }
        ++rows;
        for (uint32_t x = (a.width / 2) - 16; x + 4 <= (a.width / 2) + 16; ++x)
        {
            const bool on_floor = std::ranges::all_of(
                std::views::iota(x, x + 4), [&](uint32_t q) { return a.covered(q, y) && floor(a.world[a.at(q, y)]); }
            );
            if (!on_floor)
            {
                continue;
            }
            const auto window = [&](const std::vector<uint8_t> &codes)
            {
                const auto first = codes.begin() + static_cast<ptrdiff_t>(a.at(x, y));
                const auto [low, high] = std::minmax_element(first, first + 4);
                return *high - *low;
            };
            if (window(a.raw) < 3 || window(a.final) > 1)
            {
                ASSERT_FAIL(
                    "row " + std::to_string(y) + " at " + std::to_string(x) + ": raw spread " +
                    std::to_string(window(a.raw)) + ", final " + std::to_string(window(a.final))
                );
            }
        }
    }
    ASSERT_TRUE(rows >= 2);
}

// A step with its own crease far in front of an open plane: the denoise keeps the step's low AO out
// of the plane's pixels beside its silhouette, which keep the AO of the plane alone.
TEST(cpu_ao, edges)
{
    const std::vector<Rect> step = { { { -1.0f, -1.5f, -3.0f }, { 2.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, -3.0f } },
                                     { { -1.0f, -1.5f, -6.0f }, { 2.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } } };
    const Rect plane = { { -40.0f, -40.0f, -20.0f }, { 80.0f, 0.0f, 0.0f }, { 0.0f, 80.0f, 0.0f } };
    const prep::PreparedScene scene = scene_of({ mesh_of(step), mesh_of({ plane }) });
    const prep::PreparedScene alone = scene_of({ mesh_of({ plane }) });
    frame::FrameDesc f = frame_of(128, 96, 0.3f);
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    frame::FrameDesc g = frame_of(128, 96, 0.3f);
    add_draw(g, 0, 0);
    const AoCodes a = ao_codes(scene, f);
    const AoCodes b = ao_codes(alone, g);
    uint32_t beside = 0;
    for (uint32_t y = 2; y + 2 < a.height; ++y)
    {
        for (uint32_t x = 2; x + 2 < a.width; ++x)
        {
            if (a.instance[a.at(x, y)] != 1)
            {
                continue;
            }
            bool dark_neighbor = false;
            for (uint32_t qy = y - 2; qy <= y + 2; ++qy)
            {
                for (uint32_t qx = x - 2; qx <= x + 2; ++qx)
                {
                    dark_neighbor = dark_neighbor || (a.instance[a.at(qx, qy)] == 0 && a.final[a.at(qx, qy)] < 200);
                }
            }
            if (dark_neighbor)
            {
                ASSERT_TRUE(std::abs(int{ a.final[a.at(x, y)] } - int{ b.final[b.at(x, y)] }) <= 2);
                ++beside;
            }
        }
    }
    ASSERT_TRUE(beside >= 4);
}

// An open plane at 60 degrees to the view that runs past the image's sides: a pixel near the border
// has AO as if the image went on, which a wider image with the same pixels shows. Samples outside
// the image are skipped; clamped to the edge they left their slice and darkened the plane to 159.
TEST(cpu_ao, border)
{
    const float c = std::cos(std::numbers::pi_v<float> / 3.0f);
    const float s = std::sin(std::numbers::pi_v<float> / 3.0f);
    for (const bool orthographic : { false, true })
    {
        for (const float side : { 1.0f, -1.0f })
        {
            const vec3 u{ 40.0f * c, 0.0f, -40.0f * side * s };
            const vec3 v{ 0.0f, 30.0f, 0.0f };
            const prep::PreparedScene scene =
                scene_of({ mesh_of({ { vec3{ 0.0f, -15.0f, -6.0f } - (u * 0.5f), u, v } }) });
            frame::FrameDesc f = frame_of(128, 96, 0.0f, orthographic);
            add_draw(f, 0, 0);
            // Twice the size at half the scale: pixel (x, y) of f is pixel (x + 64, y + 48) here.
            frame::FrameDesc wide = frame_of(256, 192, 0.0f, orthographic);
            add_draw(wide, 0, 0);
            wide.view.projection = f.view.projection;
            wide.view.projection.m[0][0] *= 0.5f;
            wide.view.projection.m[1][1] *= 0.5f;
            const std::optional<mat4> inverse_projection = inverse(wide.view.projection);
            ASSERT_TRUE(inverse_projection.has_value());
            wide.view.inverse_projection = *inverse_projection;
            const AoCodes a = ao_codes(scene, f);
            const AoCodes b = ao_codes(scene, wide);
            uint32_t edge = 0;
            for (uint32_t y = 0; y < a.height; ++y)
            {
                for (uint32_t x = 0; x < a.width; ++x)
                {
                    if (!a.covered(x, y))
                    {
                        continue;
                    }
                    ASSERT_TRUE(std::abs(int{ a.final[a.at(x, y)] } - int{ b.final[b.at(x + 64, y + 48)] }) <= 1);
                    edge += x == 0 || x + 1 == a.width ? 1U : 0U;
                }
            }
            ASSERT_TRUE(edge >= 90);
        }
    }
}

// Pixels without a surface keep the background, and a frame that covers nothing runs no AO pass
// and allocates no planes.
TEST(cpu_ao, empty)
{
    const prep::PreparedScene scene = scene_of({ mesh_of(corner(0.4f)) });
    platform::ThreadPool pool(4);
    frame::FrameDesc f = frame_of(64, 48, 0.0f);
    add_draw(f, 0, 0);
    frame::FrameDesc off = f;
    off.look.ao = false;
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> with = bytes_of(cpu->render(f));
    const std::vector<uint8_t> without = bytes_of(cpu->render(off));
    const AoCodes a = ao_codes(scene, f);
    uint32_t empty = 0;
    for (size_t i = 0; i < a.final.size(); ++i)
    {
        if (a.depth[i] == 0.0f)
        {
            ASSERT_TRUE(same_pixel(with, without, i));
            ++empty;
        }
    }
    ASSERT_TRUE(empty > 100);

    constexpr uint32_t size = 512;
    frame::FrameDesc nothing = frame_of(size, size, 0.0f);
    const std::unique_ptr<render::Backend> fresh = cpu_backend(pool);
    upload(*fresh, scene);
    const std::optional<size_t> before = heap_bytes();
    static_cast<void>(fresh->render(nothing));
    const std::optional<size_t> after = heap_bytes();
    ASSERT_FALSE(has_pass(fresh->stats(), "ao"));
    ASSERT_FALSE(has_pass(fresh->stats(), "ao prepass"));
    // A first frame allocates its image, 4 bytes per pixel; the planes would add 9 more.
    if (before && after && *after > *before)
    {
        ASSERT_TRUE(*after - *before < size_t{ size } * size * 6);
    }
}

// AO off renders as on a backend that never ran AO, whatever an earlier frame of the backend did
// with AO on.
TEST(cpu_ao, off)
{
    prep::PreparedScene scene = scene_of({ mesh_of(corner(4.5f)) });
    frame::FrameDesc f = frame_of(96, 72, 0.5f);
    add_draw(f, 0, 0);
    light_by_environment(scene, f);
    frame::FrameDesc off = f;
    off.look.ao = false;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> fresh = cpu_backend(pool);
    upload(*fresh, scene);
    const std::vector<uint8_t> base = bytes_of(fresh->render(off));
    ASSERT_FALSE(has_pass(fresh->stats(), "ao"));
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> on = bytes_of(cpu->render(f));
    ASSERT_TRUE(has_pass(cpu->stats(), "ao"));
    ASSERT_TRUE(on != base);
    ASSERT_TRUE(bytes_of(cpu->render(off)) == base);
    ASSERT_FALSE(has_pass(cpu->stats(), "ao"));
}

// A crease whose occlusion map reads 0.5 where AO is above it: the indirect light takes the map's
// weight alone, as with AO off, not their product.
TEST(cpu_ao, min_with_occlusion)
{
    prep::PreparedScene scene = scene_of({ mesh_of(framed_corner(1.4f)) });
    prep::PreparedImage half;
    half.format = prep::TexelFormat::RGBA8;
    half.levels.push_back({ 1, 1, 0 });
    half.texels = { 128, 0, 0, 255, 0, 0, 0, 0 };
    scene.images.push_back(half);
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });
    scene.materials.back().occlusion_texture.texture = 0;
    frame::FrameDesc f = frame_of(160, 120, 0.4f);
    // Darker than the other creases, so some pixels fall below the map's 0.5.
    f.ao_radius = 0.8f;
    add_draw(f, 0, 0);
    light_by_environment(scene, f);
    frame::FrameDesc off = f;
    off.look.ao = false;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> with = bytes_of(cpu->render(f));
    const std::vector<uint8_t> without = bytes_of(cpu->render(off));
    const AoCodes a = ao_codes(scene, f);
    uint32_t crease = 0;
    uint32_t darker = 0;
    for (size_t i = 0; i < a.final.size(); ++i)
    {
        const bool same = same_pixel(with, without, i);
        if (a.final[i] >= 129)
        {
            ASSERT_TRUE(same);
            crease += a.final[i] <= 180 ? 1U : 0U;
        }
        else if (a.depth[i] != 0.0f && a.final[i] < 120)
        {
            ASSERT_TRUE(with[i * 4] < without[i * 4]);
            ++darker;
        }
    }
    ASSERT_TRUE(crease >= 20);
    ASSERT_TRUE(darker >= 1);
}

// The ground catcher under a box with only the environment's light: s = 1 - ao darkens it at the
// box's foot and leaves it open farther out.
TEST(cpu_ao, ground)
{
    prep::PreparedScene scene = ground_scene();
    frame::FrameDesc f = ground_frame(128, 96);
    light_by_environment(scene, f);
    frame::FrameDesc off = f;
    off.look.ao = false;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> with = bytes_of(cpu->render(f));
    const std::vector<uint8_t> without = bytes_of(cpu->render(off));
    const AoCodes a = ao_codes(scene, f);
    uint32_t foot = 0;
    uint32_t open = 0;
    for (size_t i = 0; i < a.final.size(); ++i)
    {
        if (a.instance[i] != render::cpu::GROUND_INSTANCE)
        {
            continue;
        }
        if (a.final[i] < 200)
        {
            // Transmittance ao over the gray background.
            ASSERT_TRUE(with[i * 4] < without[i * 4]);
            ++foot;
        }
        else if (a.final[i] == 255)
        {
            ASSERT_TRUE(same_pixel(with, without, i));
            ++open;
        }
    }
    ASSERT_TRUE(foot >= 20);
    ASSERT_TRUE(open >= 1000);
}

// The planes exist only while frames render with AO; the queries work either way.
TEST(cpu_ao, memory)
{
    render::cpu::AoTargets targets;
    frame::FrameDesc f = frame_of(100, 70, 0.0f);
    static_cast<void>(targets.fit(f, 4, 3, 3, 3));
    ASSERT_TRUE(targets.capacity_bytes() >= size_t{ 128 + 16 } * 70 * 9);
    targets.release();
    ASSERT_EQ(targets.capacity_bytes(), size_t{ 0 });

    const prep::PreparedScene scene = scene_of({ mesh_of(corner(4.5f)) });
    constexpr uint32_t size = 512;
    frame::FrameDesc on = frame_of(size, size, 0.5f);
    add_draw(on, 0, 0);
    frame::FrameDesc off = on;
    off.look.ao = false;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    static_cast<void>(cpu->render(on));
    ASSERT_TRUE(cpu->id_at(size / 2, size / 2).has_value());
    ASSERT_TRUE(std::isfinite(cpu->depth_at(size / 2, size / 2)));
    const std::optional<size_t> held = heap_bytes();
    static_cast<void>(cpu->render(off));
    const std::optional<size_t> freed = heap_bytes();
    ASSERT_TRUE(cpu->id_at(size / 2, size / 2).has_value());
    if (held && freed)
    {
        // Depth, normal and raw planes: 9 bytes per pixel.
        ASSERT_TRUE(*held >= *freed + (size_t{ size } * size * 8));
    }
}

// Tiles go to threads in any split, and the baseline level differs from the best one only in the
// last bits of the shared math.
TEST(cpu_ao, threads_and_levels)
{
    std::vector<std::pair<prep::PreparedScene, frame::FrameDesc>> cases;
    {
        prep::PreparedScene scene = scene_of({ mesh_of(corner(4.5f)) });
        frame::FrameDesc f = frame_of(211, 137, 0.5f);
        add_draw(f, 0, 0);
        light_by_environment(scene, f);
        cases.emplace_back(std::move(scene), f);
    }
    {
        prep::PreparedScene scene = ground_scene();
        frame::FrameDesc f = ground_frame(211, 137);
        light_by_environment(scene, f);
        cases.emplace_back(std::move(scene), f);
    }
    for (const auto &[scene, f] : cases)
    {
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
}

// Every candidate count runs, and more slices and steps find the same crease.
TEST(cpu_ao, candidate_counts)
{
    const prep::PreparedScene scene = scene_of({ mesh_of(framed_corner(1.4f)) });
    frame::FrameDesc f = frame_of(128, 96, 0.4f);
    f.ao_radius = CREASE_RADIUS;
    add_draw(f, 0, 0);
    for (const auto &[slices, steps] :
         { std::pair{ 2U, 2U }, std::pair{ 2U, 4U }, std::pair{ 3U, 3U }, std::pair{ 4U, 4U } })
    {
        expect_crease(ao_codes(scene, f, render::CpuIsa::Best, slices, steps));
    }
}
