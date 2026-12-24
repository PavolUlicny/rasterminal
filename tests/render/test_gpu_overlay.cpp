#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/types.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/render/transmission_materials.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    namespace ref = shared_math_cases::reference;
    using D3 = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;
    using Texel8 = std::array<uint8_t, 4>;

    constexpr float ZNEAR = 0.01f;
    // Orthographic frames are WIDTH by HEIGHT pixels of one unit each, centered on the -Z axis.
    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;
    // The squares' half extent: their edges fall a quarter pixel past a pixel center, so the
    // centers inside lie 0.25, 1.25 and 2.25 pixels from an edge.
    constexpr double HALF = 10.75;
    // The row through the squares' middle, and the columns 0.25, 1.25 and 2.25 pixels inside the
    // left edge.
    constexpr uint32_t ROW = 24;
    constexpr std::array<uint32_t, 3> NEAR_EDGE = { 21, 22, 23 };
    constexpr std::array<double, 3> EDGE_DISTANCE = { 0.25, 1.25, 2.25 };
    // The pixel whose center lies on the squares' diagonal.
    constexpr uint32_t DIAGONAL = 31;

    constexpr D3 SURFACE = { 0.2, 0.4, 0.6 };
    constexpr D3 EDGE = { 0.9, 0.3, 0.05 };
    constexpr D3 TINT = { 0.630757, 0.0512695, 0.215861 };

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // The eye at the origin looking down -Z over a black background, without tone mapping, so a
    // pixel shows its radiance clamped to 1. Orthographic views are `half` units tall each way.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, std::optional<float> half, uint32_t supersample = 1)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        f.look.edge_color = { static_cast<float>(EDGE[0]), static_cast<float>(EDGE[1]), static_cast<float>(EDGE[2]) };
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
        v.supersample = supersample;
        v.render_width = width * supersample;
        v.render_height = height * supersample;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    frame::FrameDesc ortho_frame(uint32_t supersample = 1)
    {
        return frame_of(WIDTH, HEIGHT, static_cast<float>(HEIGHT) / 2.0f, supersample);
    }

    // Draws mesh `mesh` with `material` as one instance moved by `offset`, its x mirrored with
    // `mirror`. Back faces are shown.
    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        frame::DrawClass draw_class = frame::DrawClass::Opaque,
        const vec3 &offset = {},
        bool mirror = false
    )
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ mirror ? -1.0f : 1.0f, 0.0f, 0.0f, offset.x }, vec4{ 0.0f, 1.0f, 0.0f, offset.y },
                   vec4{ 0.0f, 0.0f, 1.0f, offset.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.flip_winding = mirror;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
        f.instances.push_back(t);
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
            const uint8_t *row = image.row(y);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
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

    bool ran(const render::Backend &backend, std::string_view pass)
    {
        return std::ranges::any_of(
            backend.stats().passes, [pass](const render::PassTime &p) { return std::string_view(p.pass) == pass; }
        );
    }

    bool ran_transparent(const render::Backend &backend)
    {
        return std::ranges::any_of(
            backend.stats().passes, [](const render::PassTime &p)
            { return std::string_view(p.pass).find("transparent") != std::string_view::npos; }
        );
    }

    D3 mix(const D3 &a, const D3 &b, double t)
    {
        return { a[0] + ((b[0] - a[0]) * t), a[1] + ((b[1] - a[1]) * t), a[2] + ((b[2] - a[2]) * t) };
    }

    vec3 narrow(const D3 &v)
    {
        return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
    }

    // The coverage of a line `width` pixels wide at `distance` pixels from its axis
    // (shared/styles.slang's line_coverage).
    double coverage(double distance, double width)
    {
        return ref::clamp01((width / 2.0) + 0.5 - distance);
    }

    // A quad of two triangles from one polygon with corners `p` counterclockwise seen from the side
    // `normal` points to, UVs from (0, 0) at p[0] to (1, 1) at p[2], and the polygon's outline in
    // its edge masks: the diagonal from p[0] to p[2] is not an edge.
    prep::PreparedMesh quad(const std::array<D3, 4> &p, const D3 &normal, bool uvs = true)
    {
        prep::PreparedPrimitive primitive;
        for (const D3 &corner : p)
        {
            primitive.positions.push_back(narrow(corner));
        }
        primitive.normals.assign(4, narrow(normal));
        if (uvs)
        {
            primitive.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        }
        primitive.indices = { 0, 1, 2, 0, 2, 3 };
        primitive.edge_masks = { 0b011, 0b110 };
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, cy).
    prep::PreparedMesh square(double z, double half, double cx = 0.0, double cy = 0.0, bool uvs = true)
    {
        return quad(
            { D3{ cx - half, cy - half, z }, D3{ cx + half, cy - half, z }, D3{ cx + half, cy + half, z },
              D3{ cx - half, cy + half, z } },
            { 0.0, 0.0, 1.0 }, uvs
        );
    }

    // The square wound the other way, so the eye on +Z sees its back.
    prep::PreparedMesh back_square(double z, double half, double cx)
    {
        prep::PreparedMesh mesh = square(z, half, cx);
        mesh.primitives[0].indices = { 0, 2, 1, 0, 3, 2 };
        mesh.primitives[0].edge_masks = { 0b110, 0b011 };
        return mesh;
    }

    prep::Material unlit(const D3 &color, double alpha = 1.0)
    {
        prep::Material m;
        m.unlit = true;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         static_cast<float>(alpha) };
        return m;
    }

    prep::Material glass(const D3 &color, double alpha)
    {
        prep::Material m = unlit(color, alpha);
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = prep::BlendMode::Blend;
        return m;
    }

    prep::Material lit_material(const D3 &base_color)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(base_color[0]), static_cast<float>(base_color[1]),
                         static_cast<float>(base_color[2]), 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.5f;
        return m;
    }

    prep::PreparedImage constant_image(const Texel8 &texel, bool srgb, bool linear)
    {
        prep::PreparedImage image;
        image.srgb = srgb;
        image.linear = linear;
        image.levels.push_back({ 1, 1, 0 });
        image.texels.resize(4 + prep::RGBA8_TAIL_BYTES);
        std::memcpy(image.texels.data(), texel.data(), 4);
        return image;
    }

    constexpr prep::Sampler NEAREST_CLAMP = { .mag = prep::Filter::Nearest,
                                              .min = prep::Filter::Nearest,
                                              .mip = prep::Filter::Nearest,
                                              .wrap_u = prep::Wrap::ClampToEdge,
                                              .wrap_v = prep::Wrap::ClampToEdge,
                                              .anisotropy = 1.0f };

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

    // The scene most tests draw: the edged square in front of the eye, unlit in SURFACE.
    prep::PreparedScene edged_square_scene()
    {
        prep::PreparedScene scene;
        scene.meshes = { square(-3.0, HALF) };
        scene.materials = { unlit(SURFACE) };
        return scene;
    }

    frame::FrameDesc edged_frame(float width, uint32_t supersample = 1)
    {
        frame::FrameDesc f = ortho_frame(supersample);
        f.look.edges = true;
        f.look.line_width = width;
        add_draw(f, 0, 0);
        return f;
    }

    // The pixel of camera-space point `p` under the frame's perspective view.
    std::array<uint32_t, 2> pixel_of(const frame::FrameDesc &f, const D3 &p)
    {
        const mat4 &m = f.view.projection;
        std::array<double, 4> clip{};
        for (size_t r = 0; r < 4; ++r)
        {
            clip.at(r) = (static_cast<double>(m.m[0][r]) * p[0]) + (static_cast<double>(m.m[1][r]) * p[1]) +
                         (static_cast<double>(m.m[2][r]) * p[2]) + static_cast<double>(m.m[3][r]);
        }
        const double x = ((clip[0] / clip[3]) + 1.0) * 0.5 * f.view.render_width;
        const double y = (1.0 - (clip[1] / clip[3])) * 0.5 * f.view.render_height;
        return { static_cast<uint32_t>(x), static_cast<uint32_t>(y) };
    }
} // namespace

// The polygon's outline is drawn and the diagonal triangulation added is not.
TEST(gpu_overlay, outline_not_diagonals)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    const Pixels image = pixels_of(gpu.render(edged_frame(1.0f)));
    expect_codes(image.at(NEAR_EDGE[0], ROW), mix(SURFACE, EDGE, coverage(EDGE_DISTANCE[0], 1.0)), 1, "outline");
    const Pixel interior = image.at(DIAGONAL - 5, ROW);
    expect_codes(interior, SURFACE, 1, "interior");
    for (uint32_t d = 0; d < 3; ++d)
    {
        ASSERT_TRUE(image.at(DIAGONAL - 1 + d, ROW) == interior);
        ASSERT_TRUE(image.at(DIAGONAL, ROW - 1 + d) == interior);
    }
}

// Pixel centers 0.25, 1.25 and 2.25 pixels inside an edge get line_coverage's value at widths 1
// and 3.
TEST(gpu_overlay, edge_coverage)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    for (const double width : { 1.0, 3.0 })
    {
        const Pixels image = pixels_of(gpu.render(edged_frame(static_cast<float>(width))));
        for (size_t k = 0; k < NEAR_EDGE.size(); ++k)
        {
            const double e = coverage(EDGE_DISTANCE.at(k), width);
            expect_codes(
                image.at(NEAR_EDGE.at(k), ROW), mix(SURFACE, EDGE, e), 1,
                "width " + std::to_string(width) + " distance " + std::to_string(EDGE_DISTANCE.at(k))
            );
        }
    }
}

// At supersample 2 the edge is two render pixels wide, so its output pixels match supersample 1:
// one render pixel wide instead would cover the first output column 0.5 rather than 0.75.
TEST(gpu_overlay, edges_and_supersampling)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    const Pixels single = pixels_of(gpu.render(edged_frame(1.0f, 1)));
    const Pixels doubled = pixels_of(gpu.render(edged_frame(1.0f, 2)));
    for (uint32_t x = NEAR_EDGE[0] - 1; x <= NEAR_EDGE[2]; ++x)
    {
        const Pixel a = single.at(x, ROW);
        const Pixel b = doubled.at(x, ROW);
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_TRUE(std::abs(static_cast<int>(a.at(c)) - static_cast<int>(b.at(c))) <= 1);
        }
    }
    expect_codes(doubled.at(NEAR_EDGE[0], ROW), mix(SURFACE, EDGE, 0.75), 1, "supersample 2");
}

// A square in front covers the edged square's left edge: only the visible surface draws edges.
TEST(gpu_overlay, hidden_edges)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = edged_square_scene();
    scene.meshes.push_back(square(-2.0, 8.0, -10.0));
    scene.materials.push_back(unlit({ 0.7, 0.7, 0.1 }));
    upload(gpu, scene);
    frame::FrameDesc f = edged_frame(1.0f);
    add_draw(f, 1, 1);
    const Pixels image = pixels_of(gpu.render(f));
    expect_codes(image.at(NEAR_EDGE[0], ROW), { 0.7, 0.7, 0.1 }, 0, "hidden edge");
    ASSERT_TRUE(image.at(NEAR_EDGE[0], ROW) == image.at(16, ROW));
}

// The overlay is a display color: exposure and the tone mapper leave a fully covered edge pixel at
// the edge color's codes.
TEST(gpu_overlay, overlay_ignores_exposure)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    for (const frame::ToneMapper tone : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::Agx,
                                          frame::ToneMapper::Aces, frame::ToneMapper::None })
    {
        frame::FrameDesc f = edged_frame(3.0f);
        f.look.exposure = 3.0f;
        f.look.tone_mapper = tone;
        const Pixels image = pixels_of(gpu.render(f));
        expect_codes(image.at(NEAR_EDGE[0], ROW), EDGE, 1, "full coverage");
    }
}

// Back faces take 60% of the tint over their color; front faces, and the front of a mirrored
// instance, which winds clockwise on screen, are not tinted, while a mirrored back face is.
TEST(gpu_overlay, back_face_highlight)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { back_square(-3.0, 6.0, -16.0), square(-3.0, 6.0, 0.0), square(-3.0, 6.0, -16.0),
                     back_square(-3.0, 6.0, 0.0) };
    scene.materials = { unlit(SURFACE) };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    f.look.back_faces = frame::BackFaces::Highlighted;
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    // Mirrored about x = 0 and moved right: the front square of mesh 2 and the back square of mesh
    // 3 land at x = 16 and x = 0 below the first two.
    add_draw(f, 2, 0, frame::DrawClass::Opaque, { 0.0f, -12.0f, 0.0f }, true);
    add_draw(f, 3, 0, frame::DrawClass::Opaque, { -16.0f, -12.0f, 0.0f }, true);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 tinted = mix(SURFACE, TINT, 0.6);
    expect_codes(image.at(16, 24), tinted, 1, "back face");
    expect_codes(image.at(32, 24), SURFACE, 0, "front face");
    expect_codes(image.at(48, 36), SURFACE, 0, "mirrored front face");
    expect_codes(image.at(16, 36), tinted, 1, "mirrored back face");
}

// The base color view shows the texture times the vertex color as display codes, whatever the light
// and exposure.
TEST(gpu_overlay, base_color_view)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, HALF) };
    scene.meshes[0].primitives[0].colors.assign(4, prep::Color16{ 52428, 39321, 65535, 65535 });
    scene.images.push_back(constant_image({ 180, 120, 60, 255 }, true, false));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 } };
    prep::Material m = lit_material({ 1.0, 1.0, 1.0 });
    m.base_color_texture.texture = 0;
    scene.materials = { m };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    f.look.inspect = frame::Inspect::BaseColor;
    f.look.exposure = 2.0f;
    f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
    f.lights = { directional({ 0.2, -0.3, -1.0 }, 20.0) };
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 want = { ref::srgb_decode(180.0 / 255.0) * 0.8, ref::srgb_decode(120.0 / 255.0) * 0.6,
                      ref::srgb_decode(60.0 / 255.0) };
    expect_codes(image.at(32, 24), want, 1, "base color");
}

// Quads facing +X, +Y and +Z in world space, seen in perspective, and a +Z quad whose normal map
// turns it to +X show 0.5 n + 0.5 as codes.
TEST(gpu_overlay, normals_view)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = {
        quad(
            { D3{ -2.0, -1.0, -4.0 }, D3{ -2.0, -1.0, -6.0 }, D3{ -2.0, 1.0, -6.0 }, D3{ -2.0, 1.0, -4.0 } },
            { 1.0, 0.0, 0.0 }
        ),
        quad(
            { D3{ -1.0, -2.0, -4.0 }, D3{ 1.0, -2.0, -4.0 }, D3{ 1.0, -2.0, -6.0 }, D3{ -1.0, -2.0, -6.0 } },
            { 0.0, 1.0, 0.0 }
        ),
        square(-5.0, 0.5, 1.0, 0.0),
        square(-5.0, 0.5, -0.5, 1.1),
    };
    scene.meshes[3].primitives[0].tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
    scene.images.push_back(constant_image({ 255, 128, 128, 255 }, false, true));
    scene.samplers.push_back(NEAREST_CLAMP);
    scene.textures = { { 0, 0 } };
    prep::Material mapped = lit_material({ 0.5, 0.5, 0.5 });
    mapped.normal_texture.texture = 0;
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }), mapped };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(WIDTH, HEIGHT, std::nullopt);
    f.look.inspect = frame::Inspect::Normals;
    for (uint32_t mesh = 0; mesh < 3; ++mesh)
    {
        add_draw(f, mesh, 0);
    }
    add_draw(f, 3, 1);
    const Pixels image = pixels_of(gpu.render(f));
    const auto normal_codes = [](const D3 &n)
    {
        return D3{ ref::srgb_decode((0.5 * n[0]) + 0.5), ref::srgb_decode((0.5 * n[1]) + 0.5),
                   ref::srgb_decode((0.5 * n[2]) + 0.5) };
    };
    const std::array<std::pair<D3, D3>, 4> cases = { {
        { { -2.0, 0.0, -5.0 }, { 1.0, 0.0, 0.0 } },
        { { 0.0, -2.0, -5.0 }, { 0.0, 1.0, 0.0 } },
        { { 1.0, 0.0, -5.0 }, { 0.0, 0.0, 1.0 } },
        // The texel (1, 128 / 255, 128 / 255) maps to (1, 1 / 255, 1 / 255) in the tangent frame.
        { { -0.5, 1.1, -5.0 }, { 1.0, 1.0 / 255.0, 1.0 / 255.0 } },
    } };
    for (size_t k = 0; k < cases.size(); ++k)
    {
        const auto [at, n] = cases.at(k);
        const double norm = std::sqrt((n[0] * n[0]) + (n[1] * n[1]) + (n[2] * n[2]));
        const std::array<uint32_t, 2> pixel = pixel_of(f, at);
        expect_codes(
            image.at(pixel[0], pixel[1]), normal_codes({ n[0] / norm, n[1] / norm, n[2] / norm }), 1,
            "normal " + std::to_string(k)
        );
    }
}

// The UV checker shows uv_checker_color at the primitive's checker_uv, here its second set, with the analytic
// footprint, its light cell at (0, 0); a mesh without UVs is sRGB 0.5 gray.
TEST(gpu_overlay, uv_checker_view)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    // 32 pixels across: UVs grow 1 / 32 per pixel, and cells are 4 pixels wide.
    scene.meshes = { square(-3.0, 16.0), square(-3.0, 16.0, 0.0, 0.0, false) };
    prep::PreparedPrimitive &mapped = scene.meshes[0].primitives[0];
    mapped.uvs.insert(mapped.uvs.begin(), std::vector<vec2>(4, vec2{ 0.3f, 0.3f }));
    mapped.checker_uv = 1;
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }) };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    f.look.inspect = frame::Inspect::UvChecker;
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    for (uint32_t y = 9; y < 39; y += 3)
    {
        for (uint32_t x = 17; x < 47; x += 3)
        {
            std::array<double, render::cpu::checks::SHARED_INPUTS> in{};
            in[0] = (x + 0.5 - 16.0) / 32.0;
            in[1] = (39.5 - y) / 32.0;
            in[2] = 1.0 / 32.0;
            in[3] = 1.0 / 32.0;
            const shared_math_cases::DColor want = ref::uv_checker_color(in);
            expect_codes(image.at(x, y), { want[0], want[1], want[2] }, 1, "checker");
        }
    }
    // The cell at (0, 0) spans pixels 16 to 19 from the left and 36 to 39 from the top.
    const Pixel light = image.at(17, 38);
    const Pixel dark = image.at(21, 38);
    ASSERT_TRUE(light[0] > dark[0] && light[1] > dark[1] && light[2] > dark[2]);

    frame::FrameDesc bare = ortho_frame();
    bare.look.inspect = frame::Inspect::UvChecker;
    add_draw(bare, 1, 0);
    expect_codes(pixels_of(gpu.render(bare)).at(32, 24), { 0.214041, 0.214041, 0.214041 }, 1, "no UVs");
}

// Under every view a blend material, which frame::Runtime then draws as opaque, shows the view's
// color at full coverage over a red background, as the same material at alpha 1, and no transparent
// pass runs.
TEST(gpu_overlay, views_draw_glass_opaque)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = edged_square_scene();
    scene.materials = { glass(SURFACE, 0.3), unlit(SURFACE) };
    upload(gpu, scene);
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        std::array<Pixels, 2> images;
        for (uint32_t material = 0; material < 2; ++material)
        {
            frame::FrameDesc f = ortho_frame();
            f.look.inspect = view;
            f.look.background_colors[0] = { 1.0f, 0.0f, 0.0f };
            add_draw(f, 0, material);
            images.at(material) = pixels_of(gpu.render(f));
            ASSERT_FALSE(ran_transparent(gpu));
        }
        ASSERT_TRUE(images[0].rgba == images[1].rgba);
    }
}

// Glass at 50% in front of an edged square dims the edge's coverage by its mean transmittance.
TEST(gpu_overlay, glass_dims_the_overlay)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = edged_square_scene();
    scene.meshes.push_back(square(-2.0, 20.0));
    const D3 tint = { 0.9, 0.9, 0.2 };
    scene.materials.push_back(glass(tint, 0.5));
    upload(gpu, scene);
    for (const double width : { 1.0, 3.0 })
    {
        frame::FrameDesc f = edged_frame(static_cast<float>(width));
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        const Pixels image = pixels_of(gpu.render(f));
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran_transparent(gpu));
        }
        const D3 behind = mix(SURFACE, tint, 0.5);
        expect_codes(image.at(DIAGONAL - 5, ROW), behind, 1, "glass over the surface");
        const double e = coverage(EDGE_DISTANCE[0], width) * 0.5;
        expect_codes(image.at(NEAR_EDGE[0], ROW), mix(behind, EDGE, e), 1, "dimmed edge");
    }
}

// Refracting glass dims the edges and the back-face tint under it by its mean background weight,
// as blend glass dims them by its transmittance, and leaves the overlay out of what it refracts.
// The glass is rough so that it refracts with no offset, and tinted so that its weight is far
// from 1.
TEST(gpu_overlay, refracting_glass_dims_the_overlay)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double roughness = 0.6;
    constexpr D3 albedo = { 0.5, 0.25, 0.125 };
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, HALF), back_square(-3.0, HALF, 0.0), square(-2.0, 30.0) };
    scene.materials = { unlit(SURFACE) };
    prep::Material rough = lit_material(albedo);
    rough.roughness = static_cast<float>(roughness);
    scene.materials.push_back(render_test::transmissive(rough, 1.0, prep::AlphaClass::Opaque, scene));
    scene.transmission.max_blur = static_cast<float>(roughness);
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const auto render = [&](uint32_t mesh, bool edges, frame::BackFaces back_faces)
    {
        frame::FrameDesc f = ortho_frame();
        f.look.edges = edges;
        f.look.line_width = 1.0f;
        f.look.back_faces = back_faces;
        add_draw(f, mesh, 0);
        add_draw(f, 2, 1, frame::DrawClass::Blend);
        Pixels image = pixels_of(gpu.render(f));
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran(gpu, "backdrop"));
        }
        return image;
    };
    const std::array<double, 2> table = render_test::table_at(*scene.brdf_table, 1.0, roughness);
    const double f0 = ref::f0_from_ior(1.5);
    const double single = ref::fss_ess(f0, roughness, 1.0, table[0], table[1]);
    const double remainder = 1.0 - single - ref::fms_ems(f0, single, table[0], table[1]);
    const double dim = remainder * (albedo[0] + albedo[1] + albedo[2]) / 3.0;
    const auto decoded = [](const Pixel &p)
    { return D3{ ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0), ref::srgb_decode(p[2] / 255.0) }; };

    const Pixels plain = render(0, false, frame::BackFaces::Shown);
    const Pixels edged = render(0, true, frame::BackFaces::Shown);
    ASSERT_TRUE(edged.at(DIAGONAL - 5, ROW) == plain.at(DIAGONAL - 5, ROW));
    const double e = coverage(EDGE_DISTANCE[0], 1.0) * dim;
    expect_codes(edged.at(NEAR_EDGE[0], ROW), mix(decoded(plain.at(NEAR_EDGE[0], ROW)), EDGE, e), 1, "dimmed edge");

    const Pixels back = render(1, false, frame::BackFaces::Shown);
    const Pixels tinted = render(1, false, frame::BackFaces::Highlighted);
    expect_codes(
        tinted.at(DIAGONAL - 5, ROW), mix(decoded(back.at(DIAGONAL - 5, ROW)), TINT, 0.6 * dim), 1, "dimmed tint"
    );
}

// Over a transparent background an edge pixel of the surface is opaque with the edge composited
// over it, and empty pixels next to it stay empty.
TEST(gpu_overlay, transparent_background)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    frame::FrameDesc f = edged_frame(3.0f);
    f.look.transparent_background = true;
    const render::Image &rendered = gpu.render(f);
    ASSERT_TRUE(rendered.has_alpha);
    const Pixels image = pixels_of(rendered);
    const Pixel edge = image.at(NEAR_EDGE[1], ROW);
    expect_codes(edge, mix(SURFACE, EDGE, coverage(EDGE_DISTANCE[1], 3.0)), 1, "edge");
    ASSERT_EQ(edge[3], 255);
    ASSERT_TRUE(image.at(NEAR_EDGE[0] - 1, ROW) == (Pixel{ 0, 0, 0, 0 }));
}

// The radiance target carries the overlay, so an overlay frame adds no target memory, and a frame
// without one renders the same bytes as before any overlay frame.
TEST(gpu_overlay, overlay_lifetime)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, edged_square_scene());
    frame::FrameDesc plain = ortho_frame();
    add_draw(plain, 0, 0);
    const Pixels before = pixels_of(gpu.render(plain));
    const render::Limits without = gpu.limits();
    for (const int which : { 0, 1, 2 })
    {
        frame::FrameDesc f = plain;
        f.look.edges = which == 0;
        f.look.back_faces = which == 1 ? frame::BackFaces::Highlighted : frame::BackFaces::Culled;
        f.look.inspect = which == 2 ? frame::Inspect::Normals : frame::Inspect::None;
        static_cast<void>(gpu.render(f));
        ASSERT_EQ(gpu.limits().target_bytes_per_pixel, without.target_bytes_per_pixel);
        ASSERT_EQ(gpu.limits().target_budget, without.target_budget);
        ASSERT_TRUE(pixels_of(gpu.render(plain)).rgba == before.rgba);
    }
}

// Edges over a highlighted back face composite over the tint, with and without a view. At width 3
// the first column has full coverage, the largest overlay code shading stores.
TEST(gpu_overlay, edges_over_the_highlight)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { back_square(-3.0, HALF, 0.0) };
    scene.materials = { unlit(SURFACE) };
    upload(gpu, scene);
    const D3 tinted = mix(SURFACE, TINT, 0.6);
    for (const frame::Inspect view : { frame::Inspect::None, frame::Inspect::BaseColor })
    {
        for (const double width : { 1.0, 3.0 })
        {
            frame::FrameDesc f = edged_frame(static_cast<float>(width));
            f.look.back_faces = frame::BackFaces::Highlighted;
            f.look.inspect = view;
            const Pixels image = pixels_of(gpu.render(f));
            for (size_t k = 0; k < NEAR_EDGE.size(); ++k)
            {
                const double e = coverage(EDGE_DISTANCE.at(k), width);
                expect_codes(
                    image.at(NEAR_EDGE.at(k), ROW), mix(tinted, EDGE, e), 1,
                    "width " + std::to_string(width) + " distance " + std::to_string(EDGE_DISTANCE.at(k))
                );
            }
            expect_codes(image.at(DIAGONAL - 5, ROW), tinted, 1, "interior");
        }
    }
}

// A view lights no surface, so with the ground off no shadow map or AO pass runs; the ground
// catcher still reads both.
TEST(gpu_overlay, views_skip_lighting_passes)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-5.0, 4.0), square(-3.0, 1.0) };
    scene.materials = { lit_material({ 0.8, 0.8, 0.8 }) };
    upload(gpu, scene);
    for (const bool ground : { false, true })
    {
        frame::FrameDesc f = frame_of(32, 24, 2.0f);
        f.look.inspect = frame::Inspect::Normals;
        f.look.shadows = true;
        f.look.ao = true;
        f.ao_radius = 0.2f;
        f.dirty.transforms = true;
        f.lights = { directional({ 0.3, -0.2, -1.0 }, 2.0) };
        frame::Light &l = f.lights[0];
        prep::WorldBounds bounds;
        bounds.min = { -4.0, -4.0, -5.0 };
        bounds.max = { 4.0, 4.0, -3.0 };
        bounds.center = (bounds.min + bounds.max) * 0.5;
        bounds.radius = length(bounds.max - bounds.min) * 0.5;
        const dvec3 travel = { static_cast<double>(l.direction.x), static_cast<double>(l.direction.y),
                               static_cast<double>(l.direction.z) };
        frame::ShadowMap map = frame::fit_shadow_map({ frame::LightType::Directional, {}, travel, 0.0 }, bounds);
        map.light = 0;
        l.shadow_map = 0;
        f.shadow_maps.push_back(map);
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
        add_draw(f, 0, 0);
        add_draw(f, 1, 0);
        if (ground)
        {
            f.ground = { .on = true, .center = { 0.0f, -2.0f, -4.0f }, .half_extent = 10.0f };
        }
        static_cast<void>(gpu.render(f));
        if (!gpu_test::names_passes(gpu))
        {
            SKIP("the device has no timestamps, so frames name no passes");
        }
        ASSERT_TRUE(ran(gpu, "shade"));
        ASSERT_EQ(ran(gpu, "shadow maps"), ground);
        ASSERT_EQ(ran(gpu, "ao main"), ground);
    }
}
