#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/ao.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Most cases compare a frame that draws deformed streams with a frame of a scene whose rest
// streams are those streams: the backend must draw them identically, wherever they live.
namespace
{
    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;
    constexpr float ZNEAR = 0.01f;

    // The backend with its AO report, failing the test on any validation message.
    class Backend
    {
      public:
        Backend() : m_messages(std::make_shared<gpu_test::Messages>())
        {
            render::GpuOptions options;
            options.device = gpu_test::device_selector();
            options.on_message = gpu_test::collect_into(m_messages);
            auto made = render::gpu::create_gpu_backend(options, {}, { .report = &m_ao });
            if (!made)
            {
                gpu_test::no_gpu("no GPU backend: " + made.error().message);
            }
            m_backend = std::move(*made);
        }

        ~Backend() noexcept(false)
        {
            m_backend.reset();
            if (std::uncaught_exceptions() == m_uncaught)
            {
                gpu_test::expect_none(*m_messages);
            }
        }

        Backend(const Backend &) = delete;
        Backend &operator=(const Backend &) = delete;
        Backend(Backend &&) = delete;
        Backend &operator=(Backend &&) = delete;

        render::Backend &operator*() const { return *m_backend; }
        render::Backend *operator->() const { return m_backend.get(); }
        [[nodiscard]] const render::gpu::AoReport &ao() const { return m_ao; }

      private:
        std::shared_ptr<gpu_test::Messages> m_messages;
        render::gpu::AoReport m_ao;
        std::unique_ptr<render::Backend> m_backend;
        int m_uncaught = std::uncaught_exceptions();
    };

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // Rows packed tightly, whatever the image's stride.
    std::vector<uint8_t> pixels_of(const render::Image &image)
    {
        std::vector<uint8_t> out;
        out.reserve(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            out.insert(out.end(), row, row + (size_t{ image.width } * 4));
        }
        return out;
    }

    // The eye at the origin looking down -Z over a black background, without tone mapping or an
    // environment, so camera-relative and world positions agree.
    frame::FrameDesc frame_of()
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(1.0f, static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = WIDTH;
        v.render_height = HEIGHT;
        v.output_width = WIDTH;
        v.output_height = HEIGHT;
        return f;
    }

    // Draws mesh `mesh` with `material` as one instance at its own coordinates, reading deformed
    // entry `deformed` when given. Points and lines are 3 pixels.
    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        uint32_t deformed = scene::NONE,
        frame::DrawClass draw_class = frame::DrawClass::Opaque
    )
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.deformed = deformed;
        draw.draw_class = draw_class;
        draw.size = 3.0f;
        f.draws.push_back(draw);
        f.instances.push_back(t);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.draws.size() + 6));
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // A triangle in the plane z = `z` facing +Z, around (cx, cy), with normals and UVs.
    prep::PreparedPrimitive triangle(float cx, float cy, float z, float half = 1.0f)
    {
        prep::PreparedPrimitive p;
        p.positions = { { cx - half, cy - half, z }, { cx + half, cy - half, z }, { cx, cy + half, z } };
        p.normals.assign(3, vec3{ 0.0f, 0.0f, 1.0f });
        p.uvs = { { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 0.5f, 1.0f } } };
        p.indices = { 0, 1, 2 };
        return p;
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, cy).
    prep::PreparedPrimitive square(float cx, float cy, float z, float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { cx - half, cy - half, z },
                        { cx + half, cy - half, z },
                        { cx + half, cy + half, z },
                        { cx - half, cy + half, z } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.uvs = { { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } } };
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // Adds a point primitive no frame draws. Its vertices follow the triangle lists' in the
    // position buffer but have no normals, so the deformed copies of positions and normals start at
    // different elements and a pass reading normals at a position's element reads the wrong ones.
    void add_undrawn_points(prep::PreparedScene &scene)
    {
        prep::PreparedPrimitive points;
        points.topology = scene::Topology::Points;
        points.positions = { { 0.0f, 0.0f, -1.0f }, { 0.1f, 0.0f, -1.0f } };
        scene.meshes.push_back(mesh_of(points));
    }

    prep::Material emissive(float value, prep::AlphaClass alpha_class = prep::AlphaClass::Opaque, float alpha = 1.0f)
    {
        prep::Material m;
        m.base_color = { 0.0f, 0.0f, 0.0f, alpha };
        m.emissive = { value, value, value };
        m.alpha_class = alpha_class;
        return m;
    }

    prep::Material diffuse(float value)
    {
        prep::Material m;
        m.base_color = { value, value, value, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.8f;
        return m;
    }

    frame::Light directional(const vec3 &travel)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = normalize(travel);
        l.radiance = { 2.0f, 2.0f, 2.0f };
        return l;
    }

    // The primitive's streams moved by `offset`, with its normals and tangents.
    frame::Deformed moved(const prep::PreparedPrimitive &p, const vec3 &offset, bool changed = true)
    {
        frame::Deformed d;
        for (const vec3 &position : p.positions)
        {
            d.positions.push_back(position + offset);
        }
        d.normals = p.normals;
        d.tangents = p.tangents;
        d.changed = changed;
        return d;
    }

    // A different normal per square corner, all tilted off the geometric normal, which a pass
    // falls back to when it reads none. Normals read from the wrong elements show even where they
    // are another corner's.
    std::vector<vec3> tilted_normals()
    {
        return { normalize(vec3{ 0.6f, 0.0f, 0.8f }), normalize(vec3{ 0.0f, 0.6f, 0.8f }),
                 normalize(vec3{ -0.3f, 0.2f, 0.9f }), normalize(vec3{ 0.2f, -0.5f, 0.8f }) };
    }

    // `p` with its positions, normals and tangents replaced by `streams`.
    prep::PreparedPrimitive rest_of(prep::PreparedPrimitive p, const frame::Deformed &streams)
    {
        p.positions = streams.positions;
        if (!streams.normals.empty())
        {
            p.normals = streams.normals;
        }
        if (!streams.tangents.empty())
        {
            p.tangents = streams.tangents;
        }
        return p;
    }

    // Render pixel coordinates of a camera-space point.
    std::array<uint32_t, 2> pixel_at(const frame::View &view, const vec3 &p)
    {
        const vec4 clip = view.projection * vec4{ p.x, p.y, p.z, 1.0f };
        const double x = static_cast<double>(clip.x) / static_cast<double>(clip.w);
        const double y = static_cast<double>(clip.y) / static_cast<double>(clip.w);
        return { static_cast<uint32_t>((x + 1.0) * 0.5 * view.render_width),
                 static_cast<uint32_t>((1.0 - y) * 0.5 * view.render_height) };
    }

    bool rendered_maps(const render::Backend &backend)
    {
        return std::ranges::any_of(
            backend.stats().passes, [](const render::PassTime &p) { return std::string(p.pass) == "shadow maps"; }
        );
    }

    bool throws_invalid(const std::function<void()> &call)
    {
        try
        {
            call();
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    }
} // namespace

// A deformed triangle draws where its streams put it, and picking finds it there.
TEST(gpu_deformed, triangle_draws_its_streams)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(triangle(0.0f, 0.0f, -3.0f)));
    scene.materials = { emissive(0.5f) };
    const frame::Deformed streams = moved(scene.meshes[0].primitives[0], { 1.5f, 0.0f, 0.0f });

    upload(gpu, scene);
    frame::FrameDesc rest = frame_of();
    add_draw(rest, 0, 0);
    const std::vector<uint8_t> at_rest = pixels_of(gpu.render(rest));
    frame::FrameDesc f = frame_of();
    add_draw(f, 0, 0, 0);
    f.deformed = { streams };
    const std::vector<uint8_t> deformed = pixels_of(gpu.render(f));
    ASSERT_FALSE(deformed == at_rest);

    const std::array<uint32_t, 2> centroid = pixel_at(f.view, { 1.5f, -1.0f / 3.0f, -3.0f });
    const std::optional<render::Hit> hit = gpu.id_at(centroid[0], centroid[1]);
    ASSERT_TRUE(hit.has_value());
    ASSERT_EQ(hit->draw, 0U);
    ASSERT_EQ(hit->node, f.instance_nodes[0]);
    ASSERT_EQ(hit->primitive, 0U);
    // About 3.37 along the ray to the centroid; the rest pose leaves the pixel empty.
    const float depth = gpu.depth_at(centroid[0], centroid[1]);
    ASSERT_TRUE(depth > 3.2f && depth < 3.6f);
    const std::array<uint32_t, 2> left_behind = pixel_at(f.view, { 0.0f, -1.0f / 3.0f, -3.0f });
    ASSERT_FALSE(gpu.id_at(left_behind[0], left_behind[1]).has_value());

    scene.meshes[0].primitives[0] = rest_of(scene.meshes[0].primitives[0], streams);
    upload(gpu, scene);
    ASSERT_TRUE(pixels_of(gpu.render(rest)) == deformed);
}

// Shading reads the entry's normals, and a normal-mapped primitive its tangents.
TEST(gpu_deformed, normals_and_tangents_follow)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    const auto lit_frame = [](uint32_t deformed)
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, deformed);
        f.lights.push_back(directional({ 0.3f, -0.4f, -1.0f }));
        return f;
    };
    const auto check = [&](prep::PreparedScene scene, const frame::Deformed &streams, const char *what)
    {
        upload(gpu, scene);
        const std::vector<uint8_t> at_rest = pixels_of(gpu.render(lit_frame(scene::NONE)));
        frame::FrameDesc f = lit_frame(0);
        f.deformed = { streams };
        const std::vector<uint8_t> deformed = pixels_of(gpu.render(f));
        if (deformed == at_rest)
        {
            ASSERT_FAIL(std::string(what) + ": the deformed frame shades as the rest pose");
        }
        scene.meshes[0].primitives[0] = rest_of(scene.meshes[0].primitives[0], streams);
        upload(gpu, scene);
        if (pixels_of(gpu.render(lit_frame(scene::NONE))) != deformed)
        {
            ASSERT_FAIL(std::string(what) + ": the deformed frame differs from its streams at rest");
        }
    };

    prep::PreparedScene smooth;
    smooth.meshes.push_back(mesh_of(square(0.0f, 0.0f, -3.0f, 1.0f)));
    smooth.materials = { diffuse(0.8f) };
    add_undrawn_points(smooth);
    frame::Deformed tilted = moved(smooth.meshes[0].primitives[0], {});
    tilted.normals = tilted_normals();
    check(smooth, tilted, "normals");

    // The normal map's one normal tilts toward +X, so turning the tangent frame by 90 degrees
    // about the normal moves the light's highlight.
    prep::PreparedScene mapped = smooth;
    prep::PreparedPrimitive &p = mapped.meshes[0].primitives[0];
    p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
    prep::PreparedImage image;
    image.linear = true;
    image.levels.push_back({ 1, 1, 0 });
    image.texels = { 220, 128, 200, 255 };
    image.texels.resize(4 + prep::RGBA8_TAIL_BYTES);
    mapped.images.push_back(image);
    mapped.samplers.push_back({});
    mapped.textures.push_back({ 0, 0 });
    mapped.materials[0].normal_texture.texture = 0;
    frame::Deformed turned = moved(p, {});
    turned.tangents.assign(4, vec4{ 0.0f, 1.0f, 0.0f, 1.0f });
    check(mapped, turned, "tangents");
}

// Masked and blend triangles, points and lines each draw their entry's positions.
TEST(gpu_deformed, every_draw_class)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(triangle(0.0f, 0.0f, -3.0f)));
    prep::PreparedPrimitive points;
    points.topology = scene::Topology::Points;
    points.positions = { { -0.5f, 0.0f, -3.0f }, { 0.0f, 0.5f, -3.0f }, { 0.5f, -0.5f, -3.0f } };
    scene.meshes.push_back(mesh_of(points));
    prep::PreparedPrimitive lines;
    lines.topology = scene::Topology::Lines;
    lines.positions = {
        { -1.0f, -0.5f, -3.0f }, { 1.0f, -0.5f, -3.0f }, { -1.0f, 0.5f, -3.0f }, { 1.0f, 0.8f, -3.0f }
    };
    lines.indices = { 0, 1, 2, 3 };
    scene.meshes.push_back(mesh_of(lines));
    scene.materials = { emissive(0.5f, prep::AlphaClass::Mask, 0.8f), emissive(0.7f, prep::AlphaClass::Blend, 0.5f),
                        emissive(0.9f) };

    struct Case
    {
        uint32_t mesh;
        uint32_t material;
        frame::DrawClass draw_class;
        const char *what;
    };
    const std::array<Case, 4> cases = { {
        { 0, 0, frame::DrawClass::Mask, "masked" },
        { 0, 1, frame::DrawClass::Blend, "blend" },
        { 1, 2, frame::DrawClass::Points, "points" },
        { 2, 2, frame::DrawClass::Lines, "lines" },
    } };
    for (const Case &c : cases)
    {
        const prep::PreparedPrimitive &primitive = scene.meshes[c.mesh].primitives[0];
        const frame::Deformed streams = moved(primitive, { 0.75f, -0.25f, 0.0f });
        upload(gpu, scene);
        frame::FrameDesc rest = frame_of();
        add_draw(rest, c.mesh, c.material, scene::NONE, c.draw_class);
        const std::vector<uint8_t> at_rest = pixels_of(gpu.render(rest));
        frame::FrameDesc f = frame_of();
        add_draw(f, c.mesh, c.material, 0, c.draw_class);
        f.deformed = { streams };
        const std::vector<uint8_t> deformed = pixels_of(gpu.render(f));
        if (deformed == at_rest)
        {
            ASSERT_FAIL(std::string(c.what) + ": the deformed frame draws the rest pose");
        }
        prep::PreparedScene placed = scene;
        placed.meshes[c.mesh].primitives[0] = rest_of(primitive, streams);
        upload(gpu, placed);
        if (pixels_of(gpu.render(rest)) != deformed)
        {
            ASSERT_FAIL(std::string(c.what) + ": the deformed frame differs from its streams at rest");
        }
    }
}

// A deformed caster's shadow and ambient occlusion move with it. A cached map renders again on a
// frame whose streams changed, which frame marks as a geometry change, and only then: an entry
// written while the map stays cached leaves the old shadow.
TEST(gpu_deformed, shadows_and_ao_follow)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(square(0.0f, 0.0f, -6.0f, 4.0f)));
    scene.meshes.push_back(mesh_of(square(-0.5f, 0.3f, -5.6f, 0.6f)));
    scene.materials = { diffuse(0.8f), diffuse(0.5f) };
    add_undrawn_points(scene);
    const prep::PreparedPrimitive &caster = scene.meshes[1].primitives[0];
    prep::WorldBounds bounds;
    bounds.min = { -4.0, -4.0, -6.0 };
    bounds.max = { 4.0, 4.0, -5.0 };
    bounds.center = (bounds.min + bounds.max) * 0.5;
    bounds.radius = length(bounds.max - bounds.min) * 0.5;

    const auto frame_with = [&](const std::vector<frame::Deformed> &deformed)
    {
        frame::FrameDesc f = frame_of();
        f.look.shadows = true;
        f.look.ao = true;
        f.ao_radius = 0.6f;
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
        add_draw(f, 0, 0);
        add_draw(f, 1, 1, deformed.empty() ? scene::NONE : 0);
        f.deformed = deformed;
        f.lights.push_back(directional({ 1.0f, -0.6f, -1.0f }));
        frame::Light &l = f.lights[0];
        const dvec3 travel{ static_cast<double>(l.direction.x), static_cast<double>(l.direction.y),
                            static_cast<double>(l.direction.z) };
        const frame::ShadowLight placed{ l.type, dvec3{} - bounds.center, normalize(travel), 0.0 };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = 0;
        l.shadow_map = 0;
        f.shadow_maps.push_back(map);
        f.dirty.geometry = true;
        return f;
    };
    struct Result
    {
        std::vector<uint8_t> image;
        std::vector<uint8_t> ao;
        bool maps = false;
    };
    const auto render = [&](const frame::FrameDesc &f)
    { return Result{ pixels_of(gpu.render(f)), owned.ao().final, rendered_maps(gpu) }; };
    const auto rest_render = [&](const frame::Deformed &streams)
    {
        prep::PreparedScene placed = scene;
        placed.meshes[1].primitives[0] = rest_of(caster, streams);
        upload(gpu, placed);
        return render(frame_with({}));
    };

    const auto tilted = [&](const vec3 &offset)
    {
        frame::Deformed d = moved(caster, offset);
        d.normals = tilted_normals();
        return d;
    };
    const frame::Deformed first = tilted({ 1.0f, -0.5f, 0.0f });
    const frame::Deformed second = tilted({ 0.2f, 1.0f, 0.0f });
    const Result first_rest = rest_render(first);
    const Result second_rest = rest_render(second);
    ASSERT_FALSE(first_rest.image == second_rest.image);
    ASSERT_FALSE(first_rest.ao == second_rest.ao);

    upload(gpu, scene);
    frame::FrameDesc f = frame_with({ first });
    Result r = render(f);
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(r.maps);
    }
    ASSERT_TRUE(r.image == first_rest.image);
    ASSERT_TRUE(r.ao == first_rest.ao);

    f.dirty.geometry = false;
    f.deformed[0].changed = false;
    ASSERT_FALSE(render(f).maps);

    f = frame_with({ second });
    r = render(f);
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(r.maps);
    }
    ASSERT_TRUE(r.image == second_rest.image);
    ASSERT_TRUE(r.ao == second_rest.ao);

    // The entry moves back to the first place but the frame claims no caster changed: the map
    // keeps the second shadow while the caster and its AO show the first place.
    f = frame_with({ first });
    f.dirty.geometry = false;
    r = render(f);
    ASSERT_FALSE(r.maps);
    ASSERT_TRUE(r.ao == first_rest.ao);
    ASSERT_FALSE(r.image == first_rest.image);
}

// Two nodes drawing one primitive have an entry each, and each draw reads its own.
TEST(gpu_deformed, two_entries_of_one_primitive)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(triangle(0.0f, 0.0f, -3.0f, 0.5f)));
    scene.materials = { emissive(0.5f), emissive(0.8f) };
    const prep::PreparedPrimitive &p = scene.meshes[0].primitives[0];
    const frame::Deformed left = moved(p, { -0.8f, 0.0f, 0.0f });
    const frame::Deformed right = moved(p, { 0.8f, 0.3f, 0.0f });

    upload(gpu, scene);
    frame::FrameDesc f = frame_of();
    add_draw(f, 0, 0, 0);
    add_draw(f, 0, 1, 1);
    f.deformed = { left, right };
    const std::vector<uint8_t> deformed = pixels_of(gpu.render(f));

    prep::PreparedScene placed;
    placed.meshes.push_back(mesh_of(rest_of(p, left)));
    placed.meshes.push_back(mesh_of(rest_of(p, right)));
    placed.materials = scene.materials;
    upload(gpu, placed);
    frame::FrameDesc rest = frame_of();
    add_draw(rest, 0, 0);
    add_draw(rest, 1, 1);
    ASSERT_TRUE(pixels_of(gpu.render(rest)) == deformed);
}

// An entry is written when new to the buffers or changed, and not otherwise: a frame whose
// streams moved but say they did not still draws the last ones written. Placing a later entry
// recreates the buffers and keeps the earlier entries' streams.
TEST(gpu_deformed, no_reupload)
{
    {
        const gpu_test::Gpu device;
        render::gpu::SceneGeometry geometry(*device);
        prep::PreparedScene scene;
        prep::PreparedPrimitive p = triangle(0.0f, 0.0f, -3.0f);
        p.tangents.assign(3, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        scene.meshes.push_back(mesh_of(p));
        platform::Progress progress;
        geometry.upload(scene, progress);
        const uint64_t rest_bytes = geometry.bytes();
        ASSERT_EQ(rest_bytes, render::gpu::SceneGeometry::bytes_needed(scene));
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, 0);
        f.deformed = { moved(p, { 1.0f, 0.0f, 0.0f }) };
        // Positions and normals of 12 bytes and tangents of 16, per vertex.
        constexpr uint64_t entry_bytes = uint64_t{ 3 } * (12 + 12 + 16);
        geometry.place_deformed(f);
        ASSERT_EQ(geometry.deformed_bytes_written(), entry_bytes);
        ASSERT_EQ(geometry.bytes(), rest_bytes + entry_bytes + sizeof(render::gpu::PrimitiveRecord));
        f.deformed[0].changed = false;
        geometry.place_deformed(f);
        ASSERT_EQ(geometry.deformed_bytes_written(), 0U);
        f.deformed[0].changed = true;
        geometry.place_deformed(f);
        ASSERT_EQ(geometry.deformed_bytes_written(), entry_bytes);
        ASSERT_EQ(geometry.bytes(), rest_bytes + entry_bytes + sizeof(render::gpu::PrimitiveRecord));
        device.expect_clean();
    }

    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(triangle(0.0f, 0.0f, -3.0f, 0.5f)));
    scene.materials = { emissive(0.5f) };
    const prep::PreparedPrimitive &p = scene.meshes[0].primitives[0];
    upload(gpu, scene);
    frame::FrameDesc f = frame_of();
    add_draw(f, 0, 0, 0);
    f.deformed = { moved(p, { -0.8f, 0.0f, 0.0f }) };
    const std::vector<uint8_t> first = pixels_of(gpu.render(f));
    f.deformed = { moved(p, { 0.8f, 0.0f, 0.0f }, false) };
    ASSERT_TRUE(pixels_of(gpu.render(f)) == first);

    f.deformed = { moved(p, { 0.8f, 0.0f, 0.0f }, false), moved(p, { 0.0f, 0.8f, 0.0f }) };
    add_draw(f, 0, 0, 1);
    const std::vector<uint8_t> both = pixels_of(gpu.render(f));
    prep::PreparedScene placed;
    placed.meshes.push_back(mesh_of(rest_of(p, moved(p, { -0.8f, 0.0f, 0.0f }))));
    placed.meshes.push_back(mesh_of(rest_of(p, moved(p, { 0.0f, 0.8f, 0.0f }))));
    placed.materials = scene.materials;
    upload(gpu, placed);
    frame::FrameDesc rest = frame_of();
    add_draw(rest, 0, 0);
    add_draw(rest, 1, 0);
    ASSERT_TRUE(pixels_of(gpu.render(rest)) == both);
}

// Streams that do not match the primitive and entries the frame cannot back are rejected, and
// the backend renders on after each rejection.
TEST(gpu_deformed, bad_streams)
{
    const Backend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(triangle(0.0f, 0.0f, -3.0f)));
    scene.meshes.push_back(mesh_of(square(0.0f, 0.0f, -3.0f, 0.5f)));
    scene.meshes[0].primitives[0].tangents.assign(3, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
    scene.materials = { emissive(0.5f) };
    const prep::PreparedPrimitive &p = scene.meshes[0].primitives[0];
    upload(gpu, scene);

    const auto rejects = [&](const std::function<void(frame::FrameDesc &)> &spoil)
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, 0);
        f.deformed = { moved(p, { 0.5f, 0.0f, 0.0f }) };
        spoil(f);
        return throws_invalid([&] { static_cast<void>(gpu.render(f)); });
    };
    ASSERT_TRUE(rejects([](frame::FrameDesc &f) { f.deformed[0].positions.pop_back(); }));
    ASSERT_TRUE(rejects([](frame::FrameDesc &f) { f.deformed[0].normals.pop_back(); }));
    ASSERT_TRUE(rejects([](frame::FrameDesc &f) { f.deformed[0].tangents.emplace_back(); }));
    ASSERT_TRUE(rejects([](frame::FrameDesc &f) { f.draws[0].deformed = 1; }));
    ASSERT_TRUE(rejects([](frame::FrameDesc &f) { add_draw(f, 1, 0, 0); }));

    frame::FrameDesc f = frame_of();
    add_draw(f, 0, 0, 0);
    f.deformed = { moved(p, { 0.5f, 0.0f, 0.0f }) };
    static_cast<void>(gpu.render(f));
    // Once placed, the entry keeps its primitive and its own tangents.
    ASSERT_TRUE(rejects([](frame::FrameDesc &g) { g.draws[0].mesh = 1; }));
    ASSERT_TRUE(rejects([](frame::FrameDesc &g) { g.deformed[0].tangents.clear(); }));
    static_cast<void>(gpu.render(f));
}
