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
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numbers>
#include <optional>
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
    namespace ref = shared_math_cases::reference;
    using DVec = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    // The back-face tint and coverage of styles.slang.
    constexpr DVec TINT = { 0.630757, 0.0512695, 0.215861 };
    constexpr double TINT_COVERAGE = 0.6;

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

    // Each color channel within `tolerance` codes of the display value `want`.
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
    }

    std::string at_pixel(uint32_t x, uint32_t y)
    {
        return "(" + std::to_string(x) + ", " + std::to_string(y) + ")";
    }

    // The eye at the origin looking down -Z, a black background, no tone mapping, exposure 0, no
    // lights and no environment, at an output of `width` x `height` and supersample `factor`. An
    // orthographic view shows `ymag` units above and below the axis.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = true, uint32_t factor = 1)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(1.0f, aspect, ZNEAR, 100.0f)
                                    : perspective_reverse_z(YFOV, aspect, ZNEAR);
        v.projection_kind = orthographic ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.supersample = factor;
        v.render_width = width * factor;
        v.render_height = height * factor;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    frame::InstanceTransform rows_of(const std::array<vec4, 3> &rows)
    {
        frame::InstanceTransform t;
        t.rows = rows;
        return t;
    }

    frame::InstanceTransform moved(float x, float y, float z)
    {
        return rows_of({ vec4{ 1.0f, 0.0f, 0.0f, x }, vec4{ 0.0f, 1.0f, 0.0f, y }, vec4{ 0.0f, 0.0f, 1.0f, z } });
    }

    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const frame::InstanceTransform &instance,
        frame::DrawClass draw_class = frame::DrawClass::Opaque,
        bool flip_winding = false
    )
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        draw.flip_winding = flip_winding;
        f.draws.push_back(draw);
        f.instances.push_back(instance);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // The edge masks of triangles that come in pairs (a, b, c), (a, c, d) from quads, whose
    // shared a-c edge is a diagonal.
    void quad_masks(prep::PreparedPrimitive &p)
    {
        p.edge_masks.clear();
        for (size_t t = 0; t < p.indices.size() / 3; ++t)
        {
            p.edge_masks.push_back(t % 2 == 0 ? 0b011 : 0b110);
        }
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A rectangle facing +Z at depth z, x in [x0, x1] and y in [y0, y1], as one polygon of two
    // triangles, with UV set 0 over [0, 1], the tangent along +X and white vertex colors.
    prep::PreparedPrimitive rect(float x0, float y0, float x1, float y1, float z = 0.0f)
    {
        prep::PreparedPrimitive p;
        p.positions = { { x0, y0, z }, { x1, y0, z }, { x1, y1, z }, { x0, y1, z } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        quad_masks(p);
        return p;
    }

    prep::PreparedPrimitive square(float half, float z = 0.0f)
    {
        return rect(-half, -half, half, half, z);
    }

    // A square facing unit `n` around `center`: `s` and `t` span it, cross(s, t) = n.
    prep::PreparedPrimitive facing(const vec3 &center, const vec3 &s, const vec3 &t, const vec3 &n)
    {
        prep::PreparedPrimitive p;
        p.positions = { center - s - t, center + s - t, center + s + t, center - s + t };
        p.normals.assign(4, n);
        p.tangents.assign(4, vec4{ s.x, s.y, s.z, 1.0f });
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        quad_masks(p);
        return p;
    }

    prep::Material unlit(vec3 base, float opacity = 1.0f)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, opacity };
        m.unlit = true;
        return m;
    }

    prep::Material lit(vec3 base)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.5f;
        return m;
    }

    // A one-level RGBA8 image of 4 texels square, every one `texel`, read as sRGB color or not.
    uint32_t add_constant_texture(prep::PreparedScene &scene, Pixel texel, bool srgb)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = srgb;
        image.linear = true;
        image.levels.push_back({ 4, 4, 0 });
        for (size_t i = 0; i < 16; ++i)
        {
            image.texels.insert(image.texels.end(), texel.begin(), texel.end());
        }
        image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        scene.images.push_back(std::move(image));
        scene.samplers.emplace_back();
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        return static_cast<uint32_t>(scene.textures.size() - 1);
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

    bool has_pass(const render::Backend &backend, const std::string &name)
    {
        return std::ranges::any_of(
            backend.stats().passes, [&](const render::PassTime &p) { return std::string(p.pass) == name; }
        );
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

    // A 64 x 64 orthographic frame of a black unlit square whose left edge lies at render x 8.25
    // and right edge at 55.75, with white edges of width `width`. Pixel x's center lies x + 0.25
    // pixels inside the left edge.
    frame::FrameDesc edged_frame(float width, uint32_t factor = 1)
    {
        frame::FrameDesc f = frame_of(64, 64, true, factor);
        f.look.edges = true;
        f.look.edge_color = { 1.0f, 1.0f, 1.0f };
        f.look.line_width = width;
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
        return f;
    }

    prep::PreparedScene edged_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(square(1.0f - (8.25f / 32.0f))));
        scene.materials = { unlit({ 0.0f, 0.0f, 0.0f }) };
        return scene;
    }
} // namespace

// The outline of a polygon is drawn and the diagonal between its two triangles is not.
TEST(cpu_overlay, outline_not_diagonals)
{
    const prep::PreparedScene scene = edged_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> image = bytes_of(cpu->render(edged_frame(1.0f)));
    for (uint32_t i = 16; i < 48; ++i)
    {
        ASSERT_TRUE(pixel_of(image, 64, 8, i)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, 55, i)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, i, 8)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, i, 55)[0] > 100);
        // The diagonal from the bottom left to the top right corner.
        ASSERT_EQ(pixel_of(image, 64, i, 63 - i)[0], uint8_t{ 0 });
    }
}

// Pixel centers 0.25, 1.25 and 2.25 pixels inside an edge take line_coverage at those distances.
TEST(cpu_overlay, edge_coverage)
{
    const prep::PreparedScene scene = edged_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const float width : { 1.0f, 3.0f })
    {
        const std::vector<uint8_t> image = bytes_of(cpu->render(edged_frame(width)));
        for (uint32_t k = 0; k < 3; ++k)
        {
            const double distance = 0.25 + k;
            const double e = std::clamp((static_cast<double>(width) / 2.0) + 0.5 - distance, 0.0, 1.0);
            expect_display(
                pixel_of(image, 64, 8 + k, 32), { e, e, e }, 1,
                "width " + std::to_string(width) + " left " + std::to_string(k)
            );
            expect_display(
                pixel_of(image, 64, 55 - k, 32), { e, e, e }, 1,
                "width " + std::to_string(width) + " right " + std::to_string(k)
            );
            expect_display(
                pixel_of(image, 64, 32, 8 + k), { e, e, e }, 1,
                "width " + std::to_string(width) + " top " + std::to_string(k)
            );
        }
    }
}

// An edge between two polygons at the boundary of output columns 31 and 32: at supersample 2 it is
// two render pixels wide and covers the same output pixels by the same amount.
TEST(cpu_overlay, edges_and_supersampling)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.75f, -0.75f, 0.0f, 0.75f)));
    scene.meshes.push_back(mesh_of(rect(0.0f, -0.75f, 0.75f, 0.75f)));
    scene.materials = { unlit({ 0.0f, 0.0f, 0.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    std::array<std::vector<uint8_t>, 2> images;
    for (uint32_t factor = 1; factor <= 2; ++factor)
    {
        frame::FrameDesc f = frame_of(64, 64, true, factor);
        f.look.edges = true;
        f.look.edge_color = { 1.0f, 1.0f, 1.0f };
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
        add_draw(f, 1, 0, moved(0.0f, 0.0f, -1.0f));
        images.at(factor - 1) = bytes_of(cpu->render(f));
    }
    for (uint32_t x = 26; x < 38; ++x)
    {
        const Pixel one = pixel_of(images[0], 64, x, 32);
        const Pixel two = pixel_of(images[1], 64, x, 32);
        ASSERT_TRUE(std::abs(static_cast<int>(one[0]) - static_cast<int>(two[0])) <= 1);
    }
    expect_display(pixel_of(images[1], 64, 31, 32), { 0.5, 0.5, 0.5 }, 1, "left of the edge");
    expect_display(pixel_of(images[1], 64, 32, 32), { 0.5, 0.5, 0.5 }, 1, "right of the edge");
    ASSERT_EQ(pixel_of(images[1], 64, 30, 32)[0], uint8_t{ 0 });
    ASSERT_EQ(pixel_of(images[1], 64, 33, 32)[0], uint8_t{ 0 });
}

// The right edge of a square that lies behind another square shows no edge pixels where the front
// one hides it.
TEST(cpu_overlay, hidden_edges)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.5f, -0.5f, 0.5f, 0.5f)));
    scene.meshes.push_back(mesh_of(rect(-0.2f, -0.3f, 0.9f, 0.3f)));
    scene.materials = { unlit({ 0.1f, 0.1f, 0.1f }), unlit({ 0.4f, 0.4f, 0.4f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.edges = true;
    f.look.edge_color = { 1.0f, 1.0f, 1.0f };
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
    add_draw(f, 1, 1, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const int front = code_of(0.4);
    // The back square's right edge at x 48, and its top and bottom edges at rows 16 and 47 where
    // they pass behind the front square (columns 26 to 60, rows 23 to 41).
    for (uint32_t y = 26; y < 38; ++y)
    {
        for (uint32_t x = 45; x < 52; ++x)
        {
            ASSERT_EQ(static_cast<int>(pixel_of(image, 64, x, y)[0]), front);
        }
    }
    // Where it is not hidden, the edge shows.
    ASSERT_TRUE(pixel_of(image, 64, 47, 18)[0] > 100);
}

// Full-coverage edge pixels keep the edge color's bytes under any exposure and tone mapper.
TEST(cpu_overlay, overlay_ignores_exposure)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(0.75f)));
    scene.materials = { lit({ 0.8f, 0.7f, 0.6f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr DVec color = { 0.8, 0.3, 0.1 };
    std::optional<Pixel> first;
    for (const frame::ToneMapper mapper : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::Agx,
                                            frame::ToneMapper::Aces, frame::ToneMapper::None })
    {
        for (const float exposure : { 0.0f, 3.0f })
        {
            frame::FrameDesc f = frame_of(64, 64);
            f.look.edges = true;
            f.look.edge_color = { 0.8f, 0.3f, 0.1f };
            f.look.line_width = 3.0f;
            f.look.tone_mapper = mapper;
            f.look.exposure = exposure;
            f.lights.push_back(directional({ 0.0f, 0.0f, -1.0f }, 4.0f));
            add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            // Column 8 is the square's first; its center lies 0.5 pixels inside the edge.
            const Pixel edge = pixel_of(image, 64, 8, 32);
            expect_display(edge, color, 1, "edge");
            if (!first)
            {
                first = edge;
            }
            ASSERT_TRUE(edge == *first);
            // The surface itself follows the exposure.
            ASSERT_TRUE(pixel_of(image, 64, 32, 32) != edge);
        }
    }
}

// A single-sided square seen from behind takes D * 0.4 + tint * 0.6; one seen from the front and a
// mirrored instance seen from its front keep their bytes.
TEST(cpu_overlay, back_face_highlight)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(0.4f)));
    prep::Material m = unlit({ 0.3f, 0.5f, 0.7f });
    m.double_sided = false;
    scene.materials = { m };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(96, 32);
    f.look.back_faces = frame::BackFaces::Shown;
    // Turned half a turn about Y, so the eye sees its back.
    add_draw(
        f, 0, 0,
        rows_of({ vec4{ -1.0f, 0.0f, 0.0f, -2.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, -1.0f, -1.0f } })
    );
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    add_draw(
        f, 0, 0,
        rows_of({ vec4{ -1.0f, 0.0f, 0.0f, 2.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, -1.0f } }),
        frame::DrawClass::Opaque, true
    );
    const std::vector<uint8_t> shown = bytes_of(cpu->render(f));
    f.look.back_faces = frame::BackFaces::Highlighted;
    const std::vector<uint8_t> highlighted = bytes_of(cpu->render(f));
    constexpr DVec d = { 0.3, 0.5, 0.7 };
    for (uint32_t y = 12; y < 20; ++y)
    {
        for (uint32_t x = 12; x < 20; ++x)
        {
            DVec want{};
            for (size_t c = 0; c < 3; ++c)
            {
                want.at(c) = (d.at(c) * (1.0 - TINT_COVERAGE)) + (TINT.at(c) * TINT_COVERAGE);
            }
            expect_display(pixel_of(highlighted, 96, x, y), want, 1, "back " + at_pixel(x, y));
            expect_display(pixel_of(shown, 96, x, y), d, 1, "shown back " + at_pixel(x, y));
            ASSERT_TRUE(pixel_of(highlighted, 96, x + 32, y) == pixel_of(shown, 96, x + 32, y));
            ASSERT_TRUE(pixel_of(highlighted, 96, x + 64, y) == pixel_of(shown, 96, x + 64, y));
            expect_display(pixel_of(shown, 96, x + 64, y), d, 1, "mirror " + at_pixel(x, y));
        }
    }
}

// The base color view shows texture times vertex color as display codes, whatever the light and
// exposure.
TEST(cpu_overlay, base_color_view)
{
    prep::PreparedScene scene;
    prep::PreparedPrimitive p = square(0.75f);
    p.colors.assign(4, prep::Color16{ 32768, 52428, 19661, 65535 });
    scene.meshes.push_back(mesh_of(p));
    prep::Material m = lit({ 1.0f, 1.0f, 1.0f });
    constexpr Pixel texel = { 200, 100, 50, 255 };
    m.base_color_texture.texture = add_constant_texture(scene, texel, true);
    scene.materials = { m };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.inspect = frame::Inspect::BaseColor;
    f.look.exposure = 2.0f;
    f.look.tone_mapper = frame::ToneMapper::Agx;
    f.lights.push_back(directional({ 0.0f, 0.0f, -1.0f }, 20.0f));
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const DVec want = { ref::srgb_decode(200.0 / 255.0) * (32768.0 / 65535.0),
                        ref::srgb_decode(100.0 / 255.0) * (52428.0 / 65535.0),
                        ref::srgb_decode(50.0 / 255.0) * (19661.0 / 65535.0) };
    for (uint32_t y = 10; y < 54; y += 7)
    {
        for (uint32_t x = 10; x < 54; x += 7)
        {
            expect_display(pixel_of(image, 64, x, y), want, 1, at_pixel(x, y));
        }
    }
    ASSERT_TRUE(!has_pass(*cpu, "shadow maps"));
}

// The normals view of squares facing +X, +Y and +Z in world space, seen along (-1, -1, -1), and of
// a normal-mapped one facing +Z: codes 0.5 n + 0.5.
TEST(cpu_overlay, normals_view)
{
    const vec3 x = { 1.0f, 0.0f, 0.0f };
    const vec3 y = { 0.0f, 1.0f, 0.0f };
    const vec3 z = { 0.0f, 0.0f, 1.0f };
    // The view's axes: right, up and toward the eye.
    const vec3 back = normalize(vec3{ 1.0f, 1.0f, 1.0f });
    const vec3 right = normalize(vec3{ 1.0f, 0.0f, -1.0f });
    const vec3 up = cross(back, right);
    const vec3 ahead = back * -4.0f;
    const auto at = [&](float r, float u) { return ahead + (right * r) + (up * u); };
    const float h = 0.25f;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(facing(at(-0.6f, 0.4f), y * h, z * h, x)));
    scene.meshes.push_back(mesh_of(facing(at(0.6f, 0.4f), z * h, x * h, y)));
    scene.meshes.push_back(mesh_of(facing(at(-0.6f, -0.4f), x * h, y * h, z)));
    scene.meshes.push_back(mesh_of(facing(at(0.6f, -0.4f), x * h, y * h, z)));
    prep::Material mapped = lit({ 1.0f, 1.0f, 1.0f });
    constexpr Pixel texel = { 200, 100, 230, 255 };
    mapped.normal_texture.texture = add_constant_texture(scene, texel, false);
    scene.materials = { lit({ 1.0f, 1.0f, 1.0f }), mapped };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 64;
    frame::FrameDesc f = frame_of(width, height);
    f.look.inspect = frame::Inspect::Normals;
    mat4 view = mat4::identity();
    const std::array<vec3, 3> rows = { right, up, back };
    for (size_t r = 0; r < 3; ++r)
    {
        view.m[0][r] = rows.at(r).x;
        view.m[1][r] = rows.at(r).y;
        view.m[2][r] = rows.at(r).z;
    }
    f.view.view = view;
    mat4 inverse_view = mat4::identity();
    for (size_t r = 0; r < 3; ++r)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            inverse_view.m[c][r] = view.m[r][c];
        }
    }
    f.view.inverse_view = inverse_view;
    for (uint32_t mesh = 0; mesh < 4; ++mesh)
    {
        add_draw(f, mesh, mesh == 3 ? 1 : 0, moved(0.0f, 0.0f, 0.0f));
    }
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const double tx = (2.0 * 200.0 / 255.0) - 1.0;
    const double ty = (2.0 * 100.0 / 255.0) - 1.0;
    const double tz = (2.0 * 230.0 / 255.0) - 1.0;
    const double length = std::sqrt((tx * tx) + (ty * ty) + (tz * tz));
    const std::array<DVec, 4> normals = { DVec{ 1.0, 0.0, 0.0 }, DVec{ 0.0, 1.0, 0.0 }, DVec{ 0.0, 0.0, 1.0 },
                                          DVec{ tx / length, ty / length, tz / length } };
    // The squares' centers: 0.6 right or left and 0.4 up or down of a view 3 by 2 units.
    const std::array<std::array<uint32_t, 2>, 4> centers = { { { 29, 19 }, { 67, 19 }, { 29, 45 }, { 67, 45 } } };
    for (size_t i = 0; i < 4; ++i)
    {
        DVec want{};
        for (size_t c = 0; c < 3; ++c)
        {
            want.at(c) = ref::srgb_decode((0.5 * normals.at(i).at(c)) + 0.5);
        }
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                const auto px = static_cast<uint32_t>(static_cast<int>(centers.at(i)[0]) + dx);
                const auto py = static_cast<uint32_t>(static_cast<int>(centers.at(i)[1]) + dy);
                expect_display(
                    pixel_of(image, width, px, py), want, 1, "square " + std::to_string(i) + at_pixel(px, py)
                );
            }
        }
    }
}

// The UV checker's cells on a square with UVs 0 to 1, the light cell at (0, 0), and gray on a
// mesh without UVs.
TEST(cpu_overlay, uv_checker_view)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.75f, -0.75f, 0.0f, 0.75f)));
    prep::PreparedPrimitive bare = rect(0.25f, -0.25f, 0.75f, 0.25f);
    bare.uvs.clear();
    bare.tangents.clear();
    scene.meshes.push_back(mesh_of(bare));
    scene.materials = { lit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.inspect = frame::Inspect::UvChecker;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    add_draw(f, 1, 0, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // The first square spans columns 8 to 31 and rows 8 to 55, with u over 24 columns and v over 48
    // rows from the bottom.
    for (uint32_t y = 8; y < 56; ++y)
    {
        for (uint32_t x = 8; x < 32; ++x)
        {
            std::array<double, shared_math_cases::SHARED_INPUTS> in{};
            in[0] = (x + 0.5 - 8.0) / 24.0;
            in[1] = 1.0 - ((y + 0.5 - 8.0) / 48.0);
            in[2] = 1.0 / 24.0;
            in[3] = 1.0 / 48.0;
            expect_display(pixel_of(image, 64, x, y), ref::uv_checker_color(in), 1, at_pixel(x, y));
        }
    }
    // The bottom-left cell is light, the one right of it dark.
    ASSERT_TRUE(pixel_of(image, 64, 9, 54)[0] > pixel_of(image, 64, 13, 54)[0] + 30);
    for (uint32_t y = 26; y < 38; ++y)
    {
        for (uint32_t x = 42; x < 54; ++x)
        {
            expect_display(pixel_of(image, 64, x, y), { 0.214041, 0.214041, 0.214041 }, 1, "bare " + at_pixel(x, y));
        }
    }
}

// Under a view, a blend material arrives as an opaque draw (frame::Runtime::fill_draws): it shows
// the view at full coverage over what lies behind it, and the frame has no transparency pass.
TEST(cpu_overlay, views_draw_glass_opaque)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(0.75f)));
    scene.meshes.push_back(mesh_of(square(0.4f)));
    prep::Material glass = lit({ 0.2f, 0.6f, 0.9f });
    glass.base_color.w = 0.3f;
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }), glass };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        frame::FrameDesc f = frame_of(64, 64);
        f.look.inspect = view;
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
        add_draw(f, 1, 1, moved(0.0f, 0.0f, -1.0f));
        const std::vector<uint8_t> image = bytes_of(cpu->render(f));
        ASSERT_FALSE(has_pass(*cpu, "transparency"));
        frame::FrameDesc alone = f;
        alone.draws.erase(alone.draws.begin());
        const std::vector<uint8_t> only = bytes_of(cpu->render(alone));
        for (uint32_t y = 22; y < 42; ++y)
        {
            for (uint32_t x = 22; x < 42; ++x)
            {
                ASSERT_TRUE(pixel_of(image, 64, x, y) == pixel_of(only, 64, x, y));
            }
        }
        if (view == frame::Inspect::BaseColor)
        {
            expect_display(pixel_of(image, 64, 32, 32), { 0.2, 0.6, 0.9 }, 1, "glass");
        }
    }
}

// An edged black square behind a black 50% glass square: full-coverage edge pixels under the glass
// show half the edge color, the rest all of it.
TEST(cpu_overlay, glass_dims_the_overlay)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(0.75f)));
    scene.meshes.push_back(mesh_of(rect(-1.0f, -0.2f, 1.0f, 1.0f)));
    prep::Material glass = unlit({ 0.0f, 0.0f, 0.0f }, 0.5f);
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { unlit({ 0.0f, 0.0f, 0.0f }), glass };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.edges = true;
    f.look.edge_color = { 1.0f, 1.0f, 1.0f };
    f.look.line_width = 3.0f;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f));
    add_draw(f, 1, 1, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Blend);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    ASSERT_TRUE(has_pass(*cpu, "transparency"));
    // The left edge at column 8, under the glass in rows 0 to 37 and clear below.
    for (uint32_t y = 12; y < 36; ++y)
    {
        expect_display(pixel_of(image, 64, 8, y), { 0.5, 0.5, 0.5 }, 1, "under glass " + at_pixel(8, y));
    }
    for (uint32_t y = 42; y < 52; ++y)
    {
        expect_display(pixel_of(image, 64, 8, y), { 1.0, 1.0, 1.0 }, 1, "clear " + at_pixel(8, y));
    }
}

// With a transparent background, edge pixels on a surface take alpha 1 and the premultiplied over,
// and the empty pixels beside them stay empty.
TEST(cpu_overlay, transparent_background)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(1.0f - (8.25f / 32.0f))));
    scene.materials = { unlit({ 0.2f, 0.2f, 0.2f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.edges = true;
    f.look.edge_color = { 1.0f, 0.5f, 0.0f };
    f.look.transparent_background = true;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    const render::Image &rendered = cpu->render(f);
    ASSERT_TRUE(rendered.has_alpha);
    const std::vector<uint8_t> image = bytes_of(rendered);
    // Column 8's center lies 0.25 pixels inside the edge: coverage 0.75.
    const DVec want = { (0.2 * 0.25) + 0.75, (0.2 * 0.25) + (0.5 * 0.75), 0.2 * 0.25 };
    for (uint32_t y = 16; y < 48; ++y)
    {
        const Pixel edge = pixel_of(image, 64, 8, y);
        expect_display(edge, want, 1, "edge " + at_pixel(8, y));
        ASSERT_EQ(edge[3], uint8_t{ 255 });
        ASSERT_TRUE(pixel_of(image, 64, 7, y) == (Pixel{ 0, 0, 0, 0 }));
    }
}

// The overlay planes exist only while frames have an overlay.
TEST(cpu_overlay, overlay_lifetime)
{
    const prep::PreparedScene scene = edged_scene();
    constexpr size_t threads = 16;
    platform::ThreadPool pool(threads);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const frame::FrameDesc on = edged_frame(1.0f);
    frame::FrameDesc off = on;
    off.look.edges = false;
    static_cast<void>(cpu->render(off));
    const std::optional<size_t> before = heap_bytes();
    static_cast<void>(cpu->render(on));
    const std::optional<size_t> held = heap_bytes();
    static_cast<void>(cpu->render(off));
    const std::optional<size_t> freed = heap_bytes();
    if (before && held && freed)
    {
        // Four float planes of a 32 x 32 tile per pool slot.
        const size_t planes = threads * 4 * 32 * 32 * sizeof(float);
        ASSERT_TRUE(*held >= *before + planes);
        ASSERT_TRUE(*held >= *freed + planes);
    }
}

namespace
{
    // A UV sphere of radius 1 with outward normals, tangents along increasing u and quads of two
    // triangles, counterclockwise from outside.
    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        constexpr double pi = std::numbers::pi;
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = pi * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * pi * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
                p.tangents.emplace_back(
                    static_cast<float>(-std::sin(phi)), 0.0f, static_cast<float>(-std::cos(phi)), 1.0f
                );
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
        quad_masks(p);
        return p;
    }

    // A textured, normal-mapped sphere, a mirrored instance of it, a single-sided square seen from
    // behind, a square without UVs and a blend square, lit.
    prep::PreparedScene busy_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(sphere(16, 32)));
        scene.meshes.push_back(mesh_of(square(0.6f)));
        prep::PreparedPrimitive bare = square(0.4f);
        bare.uvs.clear();
        bare.tangents.clear();
        scene.meshes.push_back(mesh_of(bare));
        prep::Material textured = lit({ 0.9f, 0.8f, 0.7f });
        textured.base_color_texture.texture = add_constant_texture(scene, { 180, 120, 60, 255 }, true);
        textured.normal_texture.texture = add_constant_texture(scene, { 160, 110, 230, 255 }, false);
        prep::Material single = lit({ 0.4f, 0.7f, 0.3f });
        single.double_sided = false;
        prep::Material glass = lit({ 0.3f, 0.5f, 0.9f });
        glass.base_color.w = 0.4f;
        glass.alpha_class = prep::AlphaClass::Blend;
        scene.materials = { textured, single, glass, lit({ 0.8f, 0.8f, 0.8f }) };
        return scene;
    }

    frame::FrameDesc busy_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height, false);
        f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
        f.look.back_faces = frame::BackFaces::Shown;
        add_draw(f, 0, 0, moved(-1.0f, 0.2f, -4.0f));
        add_draw(
            f, 0, 0,
            rows_of({ vec4{ -0.8f, 0.0f, 0.0f, 1.1f }, vec4{ 0.0f, 0.8f, 0.0f, 0.3f }, vec4{ 0.0f, 0.0f, 0.8f, -3.6f } }
            ),
            frame::DrawClass::Opaque, true
        );
        add_draw(
            f, 1, 1,
            rows_of({ vec4{ -0.9f, 0.0f, 0.4f, 0.2f }, vec4{ 0.0f, 1.0f, 0.0f, -0.9f },
                      vec4{ -0.4f, 0.0f, -0.9f, -3.0f } })
        );
        add_draw(f, 2, 3, moved(-1.2f, -1.0f, -3.2f));
        add_draw(f, 1, 2, moved(0.3f, 0.0f, -2.5f), frame::DrawClass::Blend);
        f.lights.push_back(directional({ -0.3f, -0.8f, -0.5f }, 3.0f));
        return f;
    }

    // `f` over busy_scene at 1, 3 and 16 threads, and at the baseline level within the last bits
    // of the shared math.
    void expect_threads_and_levels(const frame::FrameDesc &f, const std::string &name)
    {
        const prep::PreparedScene scene = busy_scene();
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
            if (image != reference || bytes_of(cpu->render(f)) != reference)
            {
                ASSERT_FAIL(name + " at " + std::to_string(threads) + " threads");
            }
        }
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
        upload(*baseline, scene);
        const std::vector<uint8_t> low = bytes_of(baseline->render(f));
        int worst = 0;
        for (size_t i = 0; i < low.size(); ++i)
        {
            worst = std::max(worst, std::abs(static_cast<int>(low[i]) - static_cast<int>(reference[i])));
        }
        if (worst > 1)
        {
            ASSERT_FAIL(name + " at the baseline level: " + std::to_string(worst) + " codes");
        }
    }
} // namespace

// Edges, the highlight and each view are identical at every thread count, and the baseline level
// differs from the best one only in the last bits of the shared math.
TEST(cpu_overlay, threads_and_levels)
{
    const frame::FrameDesc base = busy_frame(211, 137);
    frame::FrameDesc f = base;
    f.look.edges = true;
    f.look.edge_color = { 0.9f, 0.9f, 0.2f };
    f.look.line_width = 2.0f;
    expect_threads_and_levels(f, "edges");
    f = base;
    f.look.back_faces = frame::BackFaces::Highlighted;
    expect_threads_and_levels(f, "highlight");
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        f = base;
        f.look.inspect = view;
        f.draws.back().draw_class = frame::DrawClass::Opaque;
        expect_threads_and_levels(f, "view " + std::to_string(static_cast<int>(view)));
    }
    f.look.inspect = frame::Inspect::Normals;
    f.look.flat_shading = true;
    f.look.edges = true;
    f.look.back_faces = frame::BackFaces::Highlighted;
    f.view.supersample = 2;
    f.view.render_width *= 2;
    f.view.render_height *= 2;
    expect_threads_and_levels(f, "normals, flat, edges and the highlight at supersample 2");
}
